#include "gemm.metal"

kernel void embed_rows(device const uint* prompt [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const DecodeState* s [[buffer(2)]],device float* x [[buffer(3)]],
    constant Dispatch& p [[buffer(4)]],uint index [[thread_position_in_grid]]) {
    const uint row=index/p.in_width, col=index%p.in_width;
    if (p.flags==2) s+=row;
    const uint id=p.flags==1 ? prompt[row] : s->next;
    x[index]=s->stopped ? 0.0f : weight_at(w+id*p.weight_stride,col,p.type);
}
kernel void kv_append(device const float* k [[buffer(0)]],device const float* v [[buffer(1)]],
    device half* kc [[buffer(2)]],device half* vc [[buffer(3)]],
    device const DecodeState* s [[buffer(4)]],constant Dispatch& p [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    if (s->stopped) return;
    const uint dest=s->position*p.in_width+i;
    kc[dest]=half(k[i]);
    vc[dest]=half(v[i]);
}
struct Score { float value; uint id; };

kernel void lm_head_partial(device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device Score* partial [[buffer(2)]], device const DecodeState* s [[buffer(3)]],
    constant Dispatch& p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (s->stopped) return;
    Score best={-INFINITY,0xffffffff};
    for (uint i=0;i<8;++i) {
        const uint id=group*8+i;
        if (id>=p.out_width) break;
        const float score=simd_dot_weight(x,w+id*p.weight_stride,p,lane);
        if (!isfinite(score)) { best={NAN,id};break; }
        if (score>best.value) best={score,id};
    }
    if (lane==0) partial[group]=best;
}
kernel void argmax_advance(device const Score* partial [[buffer(0)]],
    device DecodeState* state [[buffer(1)]],device uint* ids [[buffer(2)]],
    constant Dispatch& p [[buffer(3)]],uint lane [[thread_index_in_simdgroup]]) {
    if (state->stopped) return;
    Score best={-INFINITY,0xffffffff};
    bool invalid=false;
    for (uint i=lane;i<p.rows;i+=32) {
        Score at=partial[i];
        invalid|=!isfinite(at.value);
        if (at.value>best.value || (at.value==best.value && at.id<best.id)) best=at;
    }
    const float maximum=simd_max(best.value);
    const uint chosen=simd_min(best.value==maximum ? best.id : 0xffffffff);
    invalid=simd_any(invalid);
    if (lane!=0) return;
    if (invalid || chosen==0xffffffff) { state->stopped=3; return; }
    ++state->decisions;
    state->position+=p.origin;
    state->next=chosen;
    if (chosen==state->eos) { state->stopped=1; return; }
    ids[state->emitted++]=chosen;
    if (state->emitted>=state->limit) state->stopped=2;
}
kernel void slot_init(device DecodeState* state [[buffer(0)]],constant DecodeState& initial [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i==0) *state=initial;
}

kernel void head_reduce_advance(device const float* logits [[buffer(0)]],device DecodeState* states [[buffer(1)]],
    device uint* output [[buffer(2)]],device const uint* selected [[buffer(3)]],constant Dispatch& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    const uint slot=selected[row];
    device DecodeState& state=states[slot];
    if (state.stopped) return;
    logits+=row*p.out_width;
    Score best={-INFINITY,0xffffffff};
    bool invalid=false;
    for (uint i=tid;i<p.out_width;i+=128) {
        const float score=logits[i];
        invalid|=!isfinite(score);
        if (score>best.value || (score==best.value && i<best.id)) best={score,i};
    }
    const float maximum=simd_max(best.value);
    const uint chosen=simd_min(best.value==maximum ? best.id : 0xffffffff);
    const bool bad=simd_any(invalid);
    threadgroup float values[4];
    threadgroup uint ids[4], errors[4];
    if (lane==0) { values[sg]=maximum;ids[sg]=chosen;errors[sg]=bad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid!=0) return;
    best={-INFINITY,0xffffffff};
    for (uint i=0;i<4;++i) {
        if (errors[i]) {state.stopped=3;return;}
        if (values[i]>best.value || (values[i]==best.value && ids[i]<best.id)) best={values[i],ids[i]};
    }
    if (best.id==0xffffffff) {state.stopped=3;return;}
    ++state.decisions;
    state.position+=p.origin;
    state.next=best.id;
    if (best.id==state.eos) {state.stopped=1;return;}
    output[slot*p.extent+state.emitted++]=best.id;
    if (state.emitted>=state.limit) state.stopped=2;
}

kernel void head_finish(device const HeadItem* partial [[buffer(0)]],device DecodeState* states [[buffer(1)]],
    device uint* output [[buffer(2)]],device const uint* selected [[buffer(3)]],constant Dispatch& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    const uint slot=selected[row];
    device DecodeState& state=states[slot];
    if (state.stopped) return;
    HeadItem best{-INFINITY,0xffffffffu,0};
    for (uint tile=tid;tile<p.keys;tile+=128) best=choose_head(best,partial[row*p.keys+tile]);
    best=reduce_head(best);
    threadgroup HeadItem scratch[4];
    if (lane==0) scratch[sg]=best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid!=0) return;
    best=scratch[0];
    for (uint i=1;i<4;++i) best=choose_head(best,scratch[i]);
    if (best.invalid || best.id==0xffffffffu) {state.stopped=3;return;}
    ++state.decisions;
    state.position+=p.origin;
    state.next=best.id;
    if (best.id==state.eos) {state.stopped=1;return;}
    output[slot*p.extent+state.emitted++]=best.id;
    if (state.emitted>=state.limit) state.stopped=2;
}

kernel void embed_slots(device const uint* prompt [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const DecodeState* states [[buffer(2)]],device const uint* selected [[buffer(3)]],
    device float* x [[buffer(4)]],constant Dispatch& p [[buffer(5)]],uint index [[thread_position_in_grid]]) {
    const uint row=index/p.in_width,col=index%p.in_width;
    const auto state=states[selected[row/p.origin]];
    const uint id=p.flags ? prompt[row%p.origin] : state.next;
    x[index]=state.stopped ? 0.0f : weight_at(w+id*p.weight_stride,col,p.type);
}
kernel void gather_prompt_tail(device const float* x [[buffer(0)]],device float* output [[buffer(1)]],
    constant Dispatch& p [[buffer(2)]],uint index [[thread_position_in_grid]]) {
    const uint slot=index/p.in_width,j=index%p.in_width;
    output[index]=x[((slot+1)*p.origin-1)*p.in_width+j];
}
