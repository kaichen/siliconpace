#include <metal_stdlib>
using namespace metal;

// A row in a packed prefill/decode. Each utterance owns a disjoint cache span.
struct MingPosition { uint base, pos; };
struct MingNorm { uint width, add, stride, select; };

// Each SIMD group contributes one partial sum of squares.
kernel void ming_rms(device bfloat *x [[buffer(0)]],
                     device const bfloat *delta [[buffer(1)]],
                     device const bfloat *weight [[buffer(2)]],
                     device bfloat *y [[buffer(3)]],
                     constant MingNorm &p [[buffer(4)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    const uint start = (row * p.stride + p.select) * p.width;
    const uint t = sg*32 + lane;
    float values[8], square = 0;
    for (uint j=t; j<p.width; j+=128) {
        uint i = start + j;
        bfloat v = x[i];
        if (p.add) {
            uint d = (p.add == 2 ? row * p.width : start) + j;
            v = bfloat(float(v) + float(delta[d]));
            x[i] = v;
        }
        values[j/128] = float(v);
        square += float(v)*float(v);
    }
    float sum = simd_sum(square);
    if (!lane) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (partial[0]+partial[1])+(partial[2]+partial[3]);
    float scale = rsqrt(total / p.width + 1.0e-6f);
    for (uint j=t; j<p.width; j+=128)
        y[row*p.width+j] = bfloat(values[j/128]*scale*float(weight[j]));
}

kernel void ming_swiglu(device bfloat *gate [[buffer(0)]], device const bfloat *up [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    float g = float(gate[i]);
    gate[i] = bfloat((g / (1.0f + exp(-g))) * float(up[i]));
}

kernel void ming_silu(device bfloat *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float v = float(x[i]);
    x[i] = bfloat(v / (1.0f + exp(-v)));
}

kernel void ming_gelu(device bfloat *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float v = float(x[i]);
    float t = clamp(v, -10.0f, 10.0f);
    x[i] = bfloat(0.5f * v * (1.0f + tanh(0.79788456f * (t + 0.044715f * t * t * t))));
}

// Qwen2 rotates split halves, unlike the interleaved acoustic transformer.
// The K/V pair for one head shares a cache line range (64 + 64 BF16).
kernel void ming_rope_cache(device bfloat *q [[buffer(0)]],
                            device const bfloat *k [[buffer(1)]],
                            device const bfloat *v [[buffer(2)]],
                            device bfloat *cache [[buffer(3)]],
                            device const MingPosition *positions [[buffer(4)]],
                            device const float2 *phase [[buffer(5)]],
                            uint i [[thread_position_in_grid]]) {
    uint row = i / 512, lane = i % 32, head = (i / 32) % 16;
    MingPosition p = positions[row];
    float2 w = phase[p.pos * 32 + lane];
    uint at = (row * (head < 14 ? 14 : 2) + (head < 14 ? head : head - 14)) * 64 + lane;
    device const bfloat *src = head < 14 ? q : k;
    float a = float(src[at]), b = float(src[at + 32]);
    bfloat lo = bfloat(a*w.x - b*w.y), hi = bfloat(a*w.y + b*w.x);
    if (head < 14) {
        q[at] = lo;
        q[at + 32] = hi;
    } else {
        uint dst = (p.base + p.pos) * 256 + (head - 14) * 128 + lane;
        cache[dst] = lo;
        cache[dst + 32] = hi;
        cache[dst + 64] = v[at];
        cache[dst + 96] = v[at + 32];
    }
}

// One SIMD group per query head. Stable online softmax never materializes
// the attention matrix. VAE queries are restricted to their last 64 frames.
kernel void ming_causal(device const bfloat2 *q [[buffer(0)]],
                        device const bfloat2 *kv [[buffer(1)]],
                        device const MingPosition *positions [[buffer(2)]],
                        device bfloat2 *y [[buffer(3)]],
                        constant uint &window [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    uint head = i / 32, lane = i % 32;
    MingPosition p = positions[head / 14];
    uint base = (p.base * 2 + (head % 14) / 7) * 64 + lane;
    float2 query = float2(q[i]) * 0.125f, value = 0;
    float peak = -INFINITY, mass = 0;
    uint first = p.pos + 1 > window ? p.pos + 1 - window : 0;
    for (uint j = first; j <= p.pos; ++j) {
        uint at = base + j * 128;
        float score = simd_sum(dot(query, float2(kv[at])));
        float top = max(peak, score);
        float prior = exp(peak - top), weight = exp(score - top);
        value = value * prior + weight * float2(kv[at + 32]);
        mass = mass * prior + weight;
        peak = top;
    }
    y[i] = bfloat2(value / mass);
}

inline float2 ming_rotate(float2 a, float2 w) {
    return float2(bfloat2(float2(a.x*w.x - a.y*w.y, a.y*w.x + a.x*w.y)));
}

// Full attention over the 2-token aggregator or 3-token diffusion context.
kernel void ming_short(device const bfloat2 *q [[buffer(0)]],
                       device const bfloat2 *k [[buffer(1)]],
                       device const bfloat2 *v [[buffer(2)]],
                       device const float2 *phase [[buffer(3)]],
                       device bfloat2 *y [[buffer(4)]],
                       constant uint &length [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    uint pos = (i / 512) % length;
    uint start = i - pos * 512;
    float2 query = ming_rotate(float2(q[i]), phase[pos * 32 + i % 32]);
    float scores[3], peak = -INFINITY;
    for (uint j = 0; j < length; ++j) {
        float2 key = ming_rotate(float2(k[start+j*512]), phase[j * 32 + i % 32]);
        scores[j] = simd_sum(dot(query, key)) * 0.125f;
        peak = max(peak, scores[j]);
    }
    float mass = 0;
    float2 value = 0;
    for (uint j = 0; j < length; ++j) {
        float w = exp(scores[j] - peak);
        value += w * float2(v[start+j*512]);
        mass += w;
    }
    y[i] = bfloat2(value / mass);
}

// Last-layer acoustic attention: compute only the single selected token per batch item.
kernel void ming_short_select(device const bfloat2 *q [[buffer(0)]],
                              device const bfloat2 *k [[buffer(1)]],
                              device const bfloat2 *v [[buffer(2)]],
                              device const float2 *phase [[buffer(3)]],
                              device bfloat2 *y [[buffer(4)]],
                              constant uint &length [[buffer(5)]],
                              constant uint &select [[buffer(6)]],
                              uint i [[thread_position_in_grid]]) {
    uint batch = i / 512;
    uint offset = i % 512;
    uint start = batch * length * 512 + offset;
    float2 query = ming_rotate(float2(q[start + select * 512]), phase[select * 32 + i % 32]);
    float scores[3], peak = -INFINITY;
    for (uint j = 0; j < length; ++j) {
        float2 key = ming_rotate(float2(k[start + j * 512]), phase[j * 32 + i % 32]);
        scores[j] = simd_sum(dot(query, key)) * 0.125f;
        peak = max(peak, scores[j]);
    }
    float mass = 0;
    float2 value = 0;
    for (uint j = 0; j < length; ++j) {
        float w = exp(scores[j] - peak);
        value += w * float2(v[start + j * 512]);
        mass += w;
    }
    y[i] = bfloat2(value / mass);
}

kernel void ming_condition(device const bfloat *time [[buffer(0)]],
                           device const bfloat *cond [[buffer(1)]],
                           device const bfloat *empty [[buffer(2)]],
                           device const bfloat *history [[buffer(3)]],
                           device const bfloat *now [[buffer(4)]],
                           device bfloat *x [[buffer(5)]],
                           constant uint &batch [[buffer(6)]],
                           uint i [[thread_position_in_grid]]) {
    uint col = i % 1024, pos = i / 1024 % 3, row = i / 3072;
    uint j = (row % batch) * 1024 + col;
    if (pos == 0) {
        bfloat c = row < batch ? cond[j] : empty[col];
        x[i] = bfloat(float(time[col]) + float(c));
    } else {
        x[i] = pos == 1 ? history[j] : now[j];
    }
}

kernel void ming_euler(device bfloat *y [[buffer(0)]], device const bfloat *pred [[buffer(1)]],
                       constant float &dt [[buffer(2)]], uint count [[threads_per_grid]],
                       uint i [[thread_position_in_grid]]) {
    float v = float(pred[i]);
    float guided = float(bfloat(v + 2.0f * (v - float(pred[count+i]))));
    y[i] = bfloat(float(y[i]) + float(bfloat(dt * guided)));
}

kernel void ming_cls(device const bfloat *cls [[buffer(0)]], device const bfloat *patch [[buffer(1)]],
                     device bfloat *x [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    x[i] = (i & 1024) ? patch[(i / 2048) * 1024 + i % 1024] : cls[i % 1024];
}

// Each packed sequence clamps interpolation at its own endpoints.
struct MingMix { uint left, right; float mix; };
kernel void ming_upsample(device const bfloat *x [[buffer(0)]], device const MingMix *indices [[buffer(1)]],
                          device bfloat *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    MingMix m = indices[i / 896];
    float a = float(x[m.left * 896 + i % 896]);
    float b = float(x[m.right * 896 + i % 896]);
    out[i] = bfloat(a * (1.0f - m.mix) + b * m.mix);
}

// Spread long cache lookups across eight SIMD groups for small decode batches.
kernel void ming_decode(device const bfloat2 *q [[buffer(0)]],
                        device const bfloat2 *kv [[buffer(1)]],
                        device const MingPosition *positions [[buffer(2)]],
                        device bfloat2 *y [[buffer(3)]],
                        uint head [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 states[8][32];
    threadgroup float2 coef[8];
    MingPosition p = positions[head / 14];
    uint base = (p.base*2 + (head%14)/7)*64 + lane;
    float2 query = float2(q[head*32+lane]) * 0.125f, value = 0;
    float peak = -INFINITY, mass = 0;
    for (uint j=sg; j<=p.pos; j+=8) {
        uint at = base + j*128;
        float score = simd_sum(dot(query, float2(kv[at])));
        float top = max(peak, score);
        float prior = exp(peak-top), weight = exp(score-top);
        value = value*prior + weight*float2(kv[at+32]);
        mass = mass*prior + weight;
        peak = top;
    }
    states[sg][lane] = value;
    if (!lane) coef[sg] = float2(peak,mass);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    float top = simd_max(coef[lane % 8].x);
    value = 0;
    mass = 0;
    #pragma unroll
    for (uint j=0; j<8; ++j) {
        float w = exp(coef[j].x-top);
        mass += coef[j].y*w;
        value += states[j][lane]*w;
    }
    y[head*32+lane] = bfloat2(value/mass);
}

// Runtime topology probe verifying simdgroup 8x8 element mapping assumed by
// ming_mm_direct, ming_small, and ming_qkv before enabling those kernels.
kernel void ming_probe_lane_map(device const float *f_in [[buffer(0)]],
                                device const half *h_in [[buffer(1)]],
                                device const float *a_in [[buffer(2)]],
                                device const float *b_in [[buffer(3)]],
                                device float2 *f_map [[buffer(4)]],
                                device float2 *h_map [[buffer(5)]],
                                device float *mma_out [[buffer(6)]],
                                uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_float8x8 fm;
    simdgroup_load(fm, f_in, 8);
    f_map[lane] = float2(fm.thread_elements()[0], fm.thread_elements()[1]);
    simdgroup_half8x8 hm;
    simdgroup_load(hm, h_in, 8);
    h_map[lane] = float2(float(hm.thread_elements()[0]), float(hm.thread_elements()[1]));
    const uint row = (lane/4 & 4) + (lane/2 & 3);
    const uint col = (lane/4 & 2)*2 + (lane%2)*2;
    simdgroup_float8x8 a, b;
    a.thread_elements()[0] = a_in[row*8 + col];
    a.thread_elements()[1] = a_in[row*8 + col + 1];
    b.thread_elements()[0] = b_in[row*8 + col];
    b.thread_elements()[1] = b_in[row*8 + col + 1];
    auto c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_multiply_accumulate(c, a, b, c);
    simdgroup_store(c, mma_out, 8);
}
