#include "common.metal"

kernel void sub_s2_strip(device const float* mel [[buffer(0)]],device const float* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],device const float* depth [[buffer(3)]],
    device const float* depth_bias [[buffer(4)]],device float* out [[buffer(5)]],
    constant Dispatch& p [[buffer(6)]],uint3 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint Tile=4,Channels=16,First=2*Tile+1,Patch=2*First+1;
    threadgroup float patch[Patch*Patch],strip[First*First*Channels];
    const uint ch=group.x*Channels,f=group.y*Tile,t=group.z*Tile;
    const int ft=2*int(p.origin+t)-1,ff=2*int(f)-1;
    for (uint i=tid;i<Patch*Patch;i+=128) {
        const int row=2*ft-1+int(i/Patch),col=2*ff-1+int(i%Patch);
        patch[i]=(row>=0 && row<int(p.input_time) && col>=0 && col<128) ? mel[row*128+col] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<First*First*Channels;i+=128) {
        const uint j=i/Channels,row=j/First,col=j%First,c=ch+i%Channels;
        float value=0;
        if (ft+int(row)>=0 && ft+int(row)<int(p.extent) && ff+int(col)>=0 && ff+int(col)<64) {
            const auto source=patch+2*row*Patch+2*col;
            const auto filter=weights+c*9;
            float sum=0;
            for (uint y=0;y<3;++y) for(uint x=0;x<3;++x) sum+=source[y*Patch+x]*filter[y*3+x];
            value=silu(sum+bias[c]);
        }
        strip[i]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<Tile*Tile*Channels;i+=128) {
        const uint j=i/Channels,row=j/Tile,col=j%Tile,c=ch+i%Channels;
        if (t+row>=p.rows) continue;
        const auto filter=depth+c*9;
        const auto source=strip+(2*row*First+2*col)*Channels+i%Channels;
        float sum=0;
        for (uint y=0;y<3;++y) for(uint x=0;x<3;++x) sum+=source[(y*First+x)*Channels]*filter[y*3+x];
        out[((t+row)*32+f+col)*p.channels+c]=sum+depth_bias[c];
    }
}

// Strip indices are local, but boundary and stride math uses the original time axis.
kernel void sub_conv3_s2(device const float* mel [[buffer(0)]], device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]], device float* strip [[buffer(3)]],
    constant Dispatch& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint c=i%p.channels,f=i/p.channels%p.output_freq,t=i/(p.channels*p.output_freq);
    const int center_t=2*(int(t)+int(p.origin)), center_f=2*int(f);
    float sum=0;
    for (int dy=0;dy<3;++dy) {
        const int sy=center_t+dy-1;
        if (sy<0 || sy>=int(p.input_time)) continue;
        for (int dx=0;dx<3;++dx) {
            const int sx=center_f+dx-1;
            if (sx>=0 && sx<int(p.input_freq)) sum+=mel[sy*p.input_freq+sx]*w[c*9+dy*3+dx];
        }
    }
    strip[i]=silu(sum+b[c]);
}
kernel void sub_dw3_s2(device const float* in [[buffer(0)]], device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]], device float* out [[buffer(3)]],
    constant Dispatch& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint c=i%p.channels,f=i/p.channels%p.output_freq,t=i/(p.channels*p.output_freq);
    const int center_t=2*(int(t)+int(p.origin)), center_f=2*int(f);
    float sum=0;
    for (int dy=0;dy<3;++dy) {
        const int sy=center_t+dy-1;
        if (sy<0 || sy>=int(p.input_time)) continue;
        for (int dx=0;dx<3;++dx) {
            const int sx=center_f+dx-1;
            if (sx>=0 && sx<int(p.input_freq))
                sum+=in[((sy-int(p.extent))*p.input_freq+sx)*p.channels+c]*w[c*9+dy*3+dx];
        }
    }
    out[i]=sum+b[c];
}
kernel void sub_pw1_silu(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
    constant Dispatch& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint c=i%p.channels, f=i/p.channels%p.output_freq, t=i/(p.channels*p.output_freq);
    y[(t+p.origin)*p.channels*p.output_freq+c*p.output_freq+f]=x[i];
}
