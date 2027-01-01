#pragma once
#include "pace/metrics.hpp"
#include <future>
#include <memory>
#include "ane/profile.hpp"
#include "model/cohere.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <utility>
#include <vector>

namespace flash {
// Matrix views may share one fused tensor. Count just the rows consumed by
// each projection, including GGUF block scales and other packing overhead.
struct MatrixTraffic {
    size_t bytes=0,fp16=0;
    void add(Matrix m) {
        bytes+=m.tensor->bytes/m.tensor->shape[1]*m.rows;
        fp16+=2*m.tensor->shape[0]*m.rows;
    }
    double initial_duty(double base) const {
        // Only part of a GPU command streams weights. Discount at most a
        // quarter of the idle-to-work ratio using actual weight savings.
        const double saving=fp16 ? std::max(0.,1.-double(bytes)/fp16) : 0.;
        return base/(1.-(1.-base)*saving/4);
    }
};

// Only the submitter accesses the result. Destruction of an unconsumed
// async future joins the creator and releases its unique_ptr, even on errors.
class SessionMeter {
    using Meter=std::unique_ptr<sp_pace_meter,decltype(&sp_pace_destroy)>;
    std::future<Meter> pending_=std::async(std::launch::async,[]{
        return Meter(sp_pace_create(),sp_pace_destroy);
    });
    Meter meter_{nullptr,sp_pace_destroy};
public:
    void load() {meter_=pending_.get();}
    sp_pace_meter* poll() {
        if (pending_.valid() && pending_.wait_for(std::chrono::seconds(0))==std::future_status::ready)
            load();
        return meter_.get();
    }
};

// One transcription. The encoder queue serializes prediction callbacks. Only the
// Metal submitter touches the timing budget and command windows.
class AnePacing {
    using Clock=std::chrono::steady_clock;
    using Time=Clock::time_point;
    using Millis=std::chrono::duration<double,std::milli>;
public:
    enum class Stage {cross,encode,decode};
    explicit AnePacing(sp_pace_mode mode=SP_PACE_BALANCED,bool adaptive=true,bool reused_ane=false)
        : mode_(mode),adaptive_(adaptive),probe_(reused_ane && adaptive && mode==SP_PACE_MAX) {}
    bool adaptive() const {return adaptive_;}
    bool yielding() const {return cpu_scale()<1.;}
    // Only the serial Mel producer calls this, after publishing its result.
    void yield_cpu(double work_ms) {
        const double scale=cpu_scale();
        if (scale>=1) return;
        const auto start=Clock::now();
        std::this_thread::sleep_for(Millis(work_ms*(1/scale-1)));
        cpu_wait_ms+=Millis(Clock::now()-start).count();
    }
    // Keep logical waves intact. Re-evaluate after each physical Metal submit.
    uint32_t decode_slice(uint32_t remaining,size_t slots) {
        uint32_t n=remaining;
        if (adaptive_ && slots>=32) n=std::min(n,slots>=48 ? 2u : 4u);
        const double scale=gpu_scale();
        if (scale<1) n=std::min(n,slots>=32 || scale<.8 ? 2u : 4u);
        if (mode_!=SP_PACE_MAX && busy_>.35 && active_power_>0) {
            const double ratio=watts_/(busy_*active_power_);
            if (ratio>1.25) n=std::min(n,ratio>1.5 ? 2u : 4u);
        }
        ++stats.slices[n];
        return n;
    }

    void configure_traffic(const Cohere& model) {
        MatrixTraffic enc,dec;
        enc.add(model.pre_out);
        for (const auto& l:model.encoder)
            for (auto m:{l.ff1.gate,l.ff1.up,l.ff1.down,l.q,l.k,l.v,l.out,l.pw1,l.pw2,
                         l.ff2.gate,l.ff2.up,l.ff2.down}) enc.add(m);
        // Bridge and cross K/V run once at admission, outside paced decoding.
        dec.add(model.emb);
        for (const auto& l:model.decoder)
            for (auto m:{l.q,l.k,l.v,l.out,l.cq,l.co,l.ff.gate,l.ff.up,l.ff.down}) dec.add(m);
        configure_traffic(enc,dec);
    }
    void configure_traffic(MatrixTraffic enc,MatrixTraffic dec) {
        encoder_bytes_=enc.bytes;
        decoder_bytes_=dec.bytes;
        encode_=enc.initial_duty(.5);
        decode_=dec.initial_duty(2./3.);
    }
    size_t encoder_bytes() const {return encoder_bytes_;}
    size_t decoder_bytes() const {return decoder_bytes_;}
    void seed(const AneProfile& prior) {
        prior_=prior;
        active_power_=prior.active_watts;
        // Keep part of the weight-derived prior so transient contention
        // from a previous recording cannot compound indefinitely.
        if (prior.encode_duty>0) encode_=std::lerp(encode_,prior.encode_duty,.25);
        if (prior.decode_duty>0) decode_=std::lerp(decode_,prior.decode_duty,.25);
    }
    bool seeded() const {return prior_.service_ms>0;}
    bool can_expand() const {return !probe_ || full_rate();}
    void active(bool value) {active_.store(value);}
    void observe(Time start,Time end,size_t requests) {
        if (end<=last_ || end<=start) return;
        const bool gap=last_==Time{} || start-last_>(end-start)/4;
        // Two requests often finish ~30 ms apart after a ~360 ms gap. Compare
        // successive pairs, not the latency of either in-flight prediction.
        if (requests==1) update(Millis(end-(gap ? start : last_)).count());
        else if (!gap && older_!=Time{}) update(Millis(end-older_).count()/2);
        older_=gap ? Time{} : last_;
        last_=end;
    }

    // Read by the same queue that serializes observe().
    // A short stall need not persist for the entire remaining recording.
    double service_ms() const {return smoothed_ ? .75*smoothed_+.25*mean_ : prior_.service_ms;}
    // Only charge *incremental* contention, measured relative to decoding.
    // A machine-wide slowdown common to both phases already affects service.
    double interference() const {
        if (!decode_intervals_ || !encode_intervals_) return prior_.interference;
        const double confidence=std::min(encode_intervals_,decode_intervals_);
        const double loss=std::max(0.,1.-while_decoding_/while_encoding_);
        return (confidence*loss+2*prior_.interference)/(confidence+2.);
    }
    double delivery_ms() const {
        // When we charge a premium per extra encode, remove the part of the
        // measured delivery interval already explained by that same premium.
        const double share=double(encode_intervals_)/std::max<size_t>(1,encode_intervals_+decode_intervals_);
        return service_ms()*(1.-share*interference());
    }
    double metal_ms_row() const {
        if (!encoded_rows) return prior_.metal_ms_row;
        const double observed=encoded_ms/encoded_rows;
        return prior_.metal_ms_row ? .8*observed+.2*prior_.metal_ms_row : observed;
    }
    void wave(size_t decisions,size_t steps,double duration) {
        issued_+=decisions;
        if (duration>0 && steps && (!step_ms_ || duration/steps<step_ms_)) step_ms_=duration/steps;
    }
    void retired(size_t decisions) {
        ++decoded;
        finished_decisions_+=decisions;
        longest_=std::max(longest_,decisions);
    }
    double decode_cost() const {
        if (!decoded || !issued_) return prior_.decode_ms;
        // Early EOSs select short transcripts. Use the longest completed
        // sequence until representative full-wave statistics are available.
        const double observed=decoded_ms/(issued_+admitted)*longest_;
        return prior_.decode_ms ? .75*prior_.decode_ms+.25*observed : observed;
    }
    double tail_ms() const {
        if (prior_.tail_ms) return prior_.tail_ms;
        return decoded ? step_ms_*finished_decisions_/decoded : 0.;
    }
    // Called after joining both producers, never during a partial run.
    AneProfile profile(double tail) const {
        auto blend=[](double old,double current) {
            return old>0 ? .5*(old+current) : current;
        };
        return {baseline_,metal_ms_row(),blend(prior_.decode_ms,decoded_ms/decoded),
                blend(prior_.tail_ms,tail),encode_share_.mean(encode_),decode_share_.mean(decode_),
                active_power_,interference()};
    }
    // The submitter owns the meter. Charge the cost of a sample against the
    // normal gap before the next command, never against its GPU duration.
    void start_meter(SessionMeter& session,bool resident) {
        if (resident) {
            meter_=session.poll();
            sp_pace_reset(meter_);
        } else pending_=&session;
    }
    void observe_sample(const sp_pace_sample& sample) {
        stats.observe(sample);
        pressure_.store(sample.pressure);
        // Machine-wide watts during external GFX work would inflate our envelope.
        observe_power(sample.pressure&SP_PACE_GPU_DCS ? -1. : sample.gpu_watts,
                      sample.own_gpu_fraction,sample.interval_s*1000.);
    }
    void observe_power(double watts,double busy,double elapsed_ms) {
        if (!(watts>0 && std::isfinite(watts) && elapsed_ms>0 && busy>0)) {
            watts_=busy_=0;
            return;
        }
        const double alpha=watts_ ? std::min(1.,elapsed_ms/600.) : 1.;
        watts_+=alpha*(watts-watts_);
        busy_+=alpha*(std::min(1.,busy)-busy_);
        if (busy_>.35) {
            const double running=watts_/busy_;
            if (!active_power_) active_power_=running;
            else active_power_+=.1*alpha*(running-active_power_);
        }
        ++power_samples;
    }
    double watts() const {return watts_;}
    double duty(Stage stage) const {return gpu_scale()*overlap_duty(stage);}
    double overlap_duty(Stage stage) const {
        if (stage==Stage::cross || !active_.load()) return 1;
        // An idle, nominal system may spend unused GPU time while a resident
        // ANE keeps its delivery rate. The thermal/foreground budget still applies.
        if (full_rate()) return 1;
        const double target=stage==Stage::encode ? encode_ : decode_;
        const double loss=slowdown_.load();
        // A long gap between bursts can put Metal into a lower clock state.
        // Bound the combined correction, including when telemetry is absent.
        const double floor=.9*target;
        if (busy_<=.35 || !active_power_) return std::max(.93*target,target-loss);
        // Compare active watts at equal GPU occupancy. Refund little on
        // cheaper work since throttling can also lower the power reading.
        const double ratio=watts_/busy_/active_power_;
        const double refund=std::min(loss,std::max(0.,1.-ratio)*target);
        const double ceiling=std::max(.93*target,(encode_+decode_)/(2*ratio));
        return std::max(floor,std::min(target+refund,ceiling)-loss);
    }
    void before_submit(Stage stage) {
        if (pending_ && (meter_=pending_->poll())) pending_=nullptr;
        stage_.store(stage);
        const auto now=Clock::now();
        const double left=budget_-Millis(now-finished_).count()-overrun_;
        overrun_=0;
        // Cross refills can spend much of the gap mapping new cache pages.
        // Carry unpaid time to the next command, without crediting GPU work.
        if (stage==Stage::cross && gpu_scale()==1) carried_=std::max(0.,left);
        else if (left>0 && (active_.load() || yielding())) {
            std::this_thread::sleep_for(Millis(left));
            const double slept=Millis(Clock::now()-now).count();
            wait_ms+=slept;
            overrun_=std::clamp(slept-left,0.,25.);
        }
        submitted_=Clock::now();
    }
    void completed(Stage stage,double gpu_ms) {
        finished_=Clock::now();
        if (adaptive_) windows.emplace_back(submitted_,finished_);
        if (stage==Stage::decode) decoded_ms+=gpu_ms;
        if (meter_) {
            active_ms_+=gpu_ms;
            sp_pace_sample sample;
            if (sp_pace_read(meter_,active_ms_/1000.,&sample)) {
                observe_sample(sample);
                active_ms_=0;
            }
        }
        const double host=std::max(0.,Millis(finished_-submitted_).count()-gpu_ms);
        // Do not train the next run on intentional foreground or eco backoff.
        const double normal=overlap_duty(stage);
        if (normal<1) (stage==Stage::encode ? encode_share_ : decode_share_).add(gpu_ms,normal);
        const double share=normal*gpu_scale();
        budget_=std::max(0.,gpu_ms*(1/share-1)+carried_-host);
        carried_=0;
    }

    PaceStats stats;
    std::vector<std::pair<Time,Time>> windows;
    double wait_ms=0,cpu_wait_ms=0,encoded_ms=0,decoded_ms=0;
    size_t encoded=0,encoded_rows=0,decoded=0,admitted=0;
    size_t samples=0,power_samples=0;
private:
    double cpu_scale() const {return sp_pace_budget(mode_,pressure_.load());}
    bool full_rate() const {
        // Pre-existing CPU traffic need not trigger a surge detector. When
        // it exceeds the ANE traffic, slow deliveries are poor evidence of
        // spare GPU capacity. Compare traffic only over measured intervals.
        const auto& cpu=stats.cpu;
        const auto& ane=stats.ane;
        const bool crowded=cpu.time>0 && ane.time>0 && cpu.sum*ane.time>ane.sum*cpu.time;
        return steady_.load() && stats.thermal_peak==0 && !pressure_.load() && !crowded;
    }
    double gpu_scale() const {
        // Protect concurrent predictions even without foreground pressure.
        // The CPU producer and the Metal-only tail retain the requested mode.
        const bool limited=adaptive_ && active_.load() &&
            (mode_==SP_PACE_BALANCED || (probe_ && !full_rate()));
        return sp_pace_budget(limited ? SP_PACE_ECO : mode_,pressure_.load());
    }
    // Only overlapping commands contribute to the next recording's share.
    // Weight by duration so many small decode commands do not dominate it.
    struct Share {
        double work=0,span=0;
        void add(double ms,double duty) {work+=ms;span+=ms/duty;}
        double mean(double fallback) const {return span>0 ? work/span : fallback;}
    } encode_share_,decode_share_;
    void update(double interval) {
        if (!(interval>0) || !samples++) return; // Pipeline fill.
        if (!baseline_) {
            smoothed_=mean_=interval;
            baseline_=seeded() ? std::clamp(prior_.service_ms,.9*interval,interval) : interval;
        }
        const double value=std::clamp(interval,.5*smoothed_,2*smoothed_);
        mean_+=(value-mean_)/(samples-1);
        smoothed_+=.45*(value-smoothed_);
        // Track the fast envelope, with a slow release when the system load
        // changes. All control errors are ratios, independent of chip speed.
        baseline_+= (value<baseline_ ? .4 : .045)*(value-baseline_);
        const double loss=std::max(0.,smoothed_/baseline_-1.);
        const double old=slowdown_.load();
        // Back off on the first large stall, recover over several pairs.
        constexpr double tolerance=1.05;
        const double error=std::max(loss,value/baseline_-tolerance);
        if (probe_) {
            // Keep an independent fast reference. A prolonged stall must not
            // become the new baseline for resuming full-rate submissions.
            if (!fastest_ || smoothed_<fastest_) fastest_=smoothed_;
            const bool on_time=std::max(value,smoothed_)<=tolerance*fastest_;
            stable_intervals_=on_time ? stable_intervals_+1 : 0;
            steady_.store(stable_intervals_>=4);
        }
        slowdown_.store(std::clamp(.6*error,std::max(0.,old-.012),std::min(.08,old+.04)));
        const auto stage=stage_.load();
        if (stage==Stage::cross) return;
        const bool encoding=stage==Stage::encode;
        auto& n=encoding ? encode_intervals_ : decode_intervals_;
        auto& avg=encoding ? while_encoding_ : while_decoding_;
        avg+=(value-avg)/++n;
    }
    std::atomic<bool> active_{false};
    std::atomic<Stage> stage_{Stage::cross};
    std::atomic<double> slowdown_{0};
    double encode_=.5,decode_=2./3.;
    AneProfile prior_;
    size_t encoder_bytes_=0,decoder_bytes_=0;
    size_t issued_=0,finished_decisions_=0,longest_=0,encode_intervals_=0,decode_intervals_=0;
    double baseline_=0,while_encoding_=0,while_decoding_=0,step_ms_=0,active_power_=0;
    const sp_pace_mode mode_;
    const bool adaptive_,probe_;
    std::atomic<bool> steady_{false};
    double fastest_=0;
    size_t stable_intervals_=0;
    std::atomic<uint32_t> pressure_{0};
    SessionMeter* pending_=nullptr;
    sp_pace_meter* meter_=nullptr;
    double watts_=0,busy_=0,active_ms_=0;
    Time last_{},older_{},submitted_{},finished_{};
    double mean_=0,smoothed_=0,budget_=0,overrun_=0,carried_=0;
};
}
