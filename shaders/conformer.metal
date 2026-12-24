#include "common.metal"
kernel void conv_glu_dw_silu(device const float* pw [[buffer(0)]], device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]], device float* y [[buffer(3)]],
    constant Dispatch& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint d=p.in_width,c=i%d,t=i/d;
    float sum=0;
    for (uint k=0;k<p.kernel_width;++k) {
        const int at=int(t)+int(k)-int(p.kernel_width/2);
        if (at>=0 && at<int(p.rows)) {
            const uint j=at*2*d+c;
            sum+=(pw[j]*logistic(pw[j+d]))*w[c*p.kernel_width+k];
        }
    }
    y[i]=silu(sum+b[c]);
}

kernel void conv_glu_tile(device const float* pw [[buffer(0)]],device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],device float* y [[buffer(3)]],constant Dispatch& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint Channels=32,Time=16;
    threadgroup float activated[(Time+8)*Channels];
    const uint channel=group.x*Channels,time=group.y*Time;
    const int first=int(time)-int(p.kernel_width/2);
    for (uint i=tid;i<(Time+p.kernel_width-1)*Channels;i+=128) {
        const uint c=channel+i%Channels;
        const int t=first+int(i/Channels);
        float value=0;
        if (c<p.in_width && t>=0 && t<int(p.rows)) {
            const uint index=t*2*p.in_width+c;
            value=pw[index]*logistic(pw[index+p.in_width]);
        }
        activated[i]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<Time*Channels;i+=128) {
        const uint c=channel+i%Channels,t=time+i/Channels;
        if (c>=p.in_width || t>=p.rows) continue;
        float sum=0;
        for (uint j=0;j<p.kernel_width;++j) sum+=activated[i+j*Channels]*w[c*p.kernel_width+j];
        y[t*p.in_width+c]=silu(sum+b[c]);
    }
}

kernel void enc_conv9(device const float* pw [[buffer(0)]],device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],device float* y [[buffer(3)]],device const Seq* seqs [[buffer(4)]],
    device const TileRef* tiles [[buffer(5)]],constant Dispatch& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint Channels=32,Time=16;
    threadgroup float activated[(Time+8)*Channels];
    const auto tile=tiles[group.y];
    const auto sequence=seqs[tile.sequence];
    const uint d=p.in_width,channel=group.x*Channels;
    const int first=int(tile.row)-int(p.kernel_width/2);
    for (uint i=tid;i<(Time+p.kernel_width-1)*Channels;i+=128) {
        const uint c=channel+i%Channels;
        const int t=first+int(i/Channels);
        float value=0;
        if (c<d && t>=0 && t<int(sequence.length)) {
            const uint index=(sequence.offset+uint(t))*2*d+c;
            value=pw[index]*logistic(pw[index+d]);
        }
        activated[i]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<Time*Channels;i+=128) {
        const uint c=channel+i%Channels,t=tile.row+i/Channels;
        if (c>=d || t>=sequence.length) continue;
        float sum=0;
        for (uint j=0;j<p.kernel_width;++j) sum+=activated[i+j*Channels]*w[j*d+c];
        y[(sequence.offset+t)*d+c]=silu(sum+b[c]);
    }
}

kernel void enc_conv_panel(device const float* pw [[buffer(0)]],device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],device float* y [[buffer(3)]],constant Dispatch& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint Channels=32,Tile=16;
    threadgroup float activated[(Tile+8)*Channels];
    const uint channel=group.x*Channels,time=group.y*Tile,d=p.in_width;
    const int first=int(p.origin+time)-int(p.kernel_width/2);
    for (uint i=tid;i<(Tile+p.kernel_width-1)*Channels;i+=128) {
        const uint c=channel+i%Channels;
        const int t=first+int(i/Channels);
        float value=0;
        if (c<d && t>=0 && t<int(p.extent)) {
            const uint index=t*2*d+c;
            value=pw[index]*logistic(pw[index+d]);
        }
        activated[i]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<Tile*Channels;i+=128) {
        const uint c=channel+i%Channels,t=time+i/Channels;
        if (c>=d || t>=p.rows) continue;
        float sum=0;
        for (uint j=0;j<p.kernel_width;++j) sum+=activated[i+j*Channels]*w[j*d+c];
        y[t*d+c]=silu(sum+b[c]);
    }
}
