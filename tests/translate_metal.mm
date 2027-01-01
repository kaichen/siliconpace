#import <Metal/Metal.h>
#include "metal.hpp"
#include <algorithm>
#include <cstdio>

// Exercise both panel layouts, the odd final row and a partial MMA tile.
int main() {
    @autoreleasepool {
        if (!MTLCreateSystemDefaultDevice()) return 77;
        if (!enable_metal()) return 1;
        constexpr unsigned M=9, N=16, K=128;
        int8_t input[M*K];
        float sa[M*2], out[3][M*N];
        uint16_t sw[N*2];
        uint8_t weights[N*K/2];
        auto x = [](int r, int k) { return (r*37+k*19)%255-127; };
        auto w = [](int n, int k) { return (n*11+k*7)%15-7; };
        for (bool paired : {false,true}) {
            reset_weights();
            std::fill_n(weights,sizeof weights,0);
            unsigned width = paired ? 8 : 4;
            for (unsigned r=0; r<M; ++r) {
                sa[2*r] = .25f;
                sa[2*r+1] = .125f;
                for (unsigned k=0; k<K; ++k) {
                    unsigned i = paired && (r|1u)<M ? (r/2)*2*K+(k/8)*16+r%2*8+k%8 : r*K+k;
                    input[i] = x(r,k);
                }
            }
            for (unsigned n=0; n<N; ++n) {
                sw[n/8*16+n%8] = 0x3c00;
                sw[n/8*16+8+n%8] = 0x3800;
                for (unsigned k=0; k<K; ++k) {
                    unsigned i = n/8*K*4 + k/(2*width)*8*width + n%8*width + k%width;
                    weights[i] |= (w(n,k)&15) << (k/width%2*4);
                }
            }
            Projection jobs[3];
            for (int j=0; j<3; ++j) jobs[j] = {weights,sw,out[j],N,4,1,{}};
            if (!pt_project(jobs,3,input,sa,M,K,64,paired)) return 2;
            for (unsigned r=0; r<M; ++r) for (unsigned n=0; n<N; ++n) {
                int sum = 0;
                for (unsigned k=0; k<K; ++k) sum += x(r,k)*w(n,k)*(k<64 ? 4 : 1);
                for (auto &y : out) if (y[r*N+n] != .0625f*sum) {
                    fprintf(stderr,"Q4 row %u col %u: %g vs %g\n",r,n,y[r*N+n],.0625f*sum);
                    return 3;
                }
            }
        }
    }
}
