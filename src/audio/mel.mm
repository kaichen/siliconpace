#include "mel.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <numbers>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace flash {
Mel::Mel(const Cohere& model) : model_(model) {
    for (uint32_t i=0;i<512;++i) {
        uint32_t x=i, reverse=0;
        for (int bit=0;bit<9;++bit) { reverse=(reverse<<1)|(x&1);x>>=1; }
        bit_reverse_[i]=uint16_t(reverse);
    }
    // The pinned table is stepped in FP32; direct trig per bin changes weak bands.
    for (int n=2;n<=512;n*=2) {
        #pragma clang fp contract(on)
        const float angle=-2.0f*std::numbers::pi_v<float>/float(n);
        const float wr=std::cos(angle),wi=std::sin(angle);
        float cr=1,ci=0;
        for (int j=0;j<n/2;++j) {
            const int index=n/2-1+j;
            twiddle_re_[index]=cr;twiddle_im_[index]=ci;
            const float next=cr*wr-ci*wi;
            ci=cr*wi+ci*wr;
            cr=next;
        }
    }
}
uint32_t Mel::compute(std::span<const int16_t> pcm, std::span<float> output,
                      std::span<float> emphasis_workspace) const {
    #pragma clang fp contract(on)
    const auto& m=model_;
    const uint32_t frames=uint32_t(pcm.size()/m.hop);
    if (!frames || size_t(frames)*m.mels > output.size())
        throw std::runtime_error("invalid Mel frame count or capacity");
    const auto window=m.gguf.floats(*m.window);
    const auto fb=m.gguf.floats(*m.mel_fb);
    // Batch four independent transforms in NEON lanes. The pinned radix order
    // keeps narrow spectral nulls stable after feature normalization.
    using Four = float __attribute__((ext_vector_type(4)));
    constexpr uint32_t fft_size=512, bins=257, tile=128;
    const auto work_size=pcm.size()+fft_size;
    std::vector<float> owned_workspace;
    if (emphasis_workspace.empty()) {
        owned_workspace.resize(work_size);
        emphasis_workspace=owned_workspace;
    }
    if (emphasis_workspace.size()<work_size) throw std::runtime_error("Mel workspace too small");
    std::fill_n(emphasis_workspace.data(),fft_size/2,0.0f);
    std::fill_n(emphasis_workspace.data()+fft_size/2+pcm.size(),fft_size/2,0.0f);
    const auto emphasized=emphasis_workspace.first(work_size);
    auto* live=emphasized.data()+fft_size/2;
    live[0]=float(pcm[0])*0x1p-15f;
    for (size_t i=1;i<pcm.size();++i)
        live[i]=std::fma(-m.preemph,float(pcm[i-1])*0x1p-15f,float(pcm[i])*0x1p-15f);
    std::vector<float> power(tile*bins);
    std::array<Four,fft_size> real{},imag{};
    for (uint32_t first=0;first<frames;first+=tile) {
        const auto count=std::min(tile,frames-first);
        for (uint32_t row=0;row<count;row+=4) {
            const auto lanes=std::min(4u,count-row);
            // Repeat the final frame in inactive lanes. Only live lanes reach power.
            const auto* p=emphasized.data()+size_t(first+row)*m.hop;
            const auto* q=p+std::min(1u,lanes-1)*m.hop;
            const auto* r=p+std::min(2u,lanes-1)*m.hop;
            const auto* s=p+(lanes-1)*m.hop;
            const auto sample=[&](uint32_t k) {
                const uint32_t j=k-(fft_size-m.win)/2;
                return j<m.win ? Four{p[k],q[k],r[k],s[k]}*window[j] : Four{};
            };
            // Adjacent bit-reversed indices differ by 256. Fuse the real first stage.
            imag.fill(Four{});
            for (uint32_t i=0;i<fft_size;i+=2) {
                const uint32_t k=bit_reverse_[i];
                const Four a=sample(k),b=sample(k+fft_size/2);
                real[i]=a+b;
                real[i+1]=a-b;
            }
            for (uint32_t n=4;n<=fft_size;n*=2)
                for (uint32_t i=0;i<fft_size;i+=n)
                    for (uint32_t j=0;j<n/2;++j) {
                        const uint32_t a=i+j,b=a+n/2,index=n/2-1+j;
                        const float cr=twiddle_re_[index],ci=twiddle_im_[index];
                        const Four tr=real[b]*cr-imag[b]*ci;
                        const Four ti=real[b]*ci+imag[b]*cr;
                        real[b]=real[a]-tr;imag[b]=imag[a]-ti;
                        real[a]+=tr;imag[a]+=ti;
                    }
            for (uint32_t k=0;k<bins;++k) {
                const Four mag=real[k]*real[k]+imag[k]*imag[k];
                for (uint32_t lane=0;lane<lanes;++lane) power[(row+lane)*bins+k]=mag[lane];
            }
        }
        auto* features=output.data()+size_t(first)*m.mels;
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,int(count),int(m.mels),bins,
                    1.0f,power.data(),bins,fb.data(),bins,0.0f,features,int(m.mels));
        for (size_t i=0;i<size_t(count)*m.mels;++i) features[i]+=0x1p-24f;
        const int size=int(size_t(count)*m.mels);
        vvlogf(features,features,&size);
    }
    std::vector<double> mean(m.mels,0),squares(m.mels,0);
    std::vector<float> inv(m.mels);
    for (uint32_t t=0;t<frames;++t) {
        const auto* row=output.data()+size_t(t)*m.mels;
        for (uint32_t band=0;band<m.mels;++band) mean[band]+=row[band];
    }
    for (double& value:mean) value/=frames;
    for (uint32_t t=0;t<frames;++t) {
        const auto* row=output.data()+size_t(t)*m.mels;
        for (uint32_t band=0;band<m.mels;++band) {
            const double centered=row[band]-mean[band];
            squares[band]+=centered*centered;
        }
    }
    for (uint32_t band=0;band<m.mels;++band) {
        const float sigma=std::sqrt(float(squares[band]/(frames>1 ? frames-1 : 1)));
        inv[band]=1.0f/((std::isnan(sigma) ? 0.0f : sigma)+1e-5f);
    }
    for (uint32_t t=0;t<frames;++t) {
        auto* row=output.data()+size_t(t)*m.mels;
        for (uint32_t band=0;band<m.mels;++band) row[band]=float(row[band]-mean[band])*inv[band];
    }
    return frames;
}
}
