#pragma once
#include "ane/gpu_power.hpp"
#include "ane/profile.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <utility>
#include <vector>

namespace flash {
// One transcription. The encoder queue serializes prediction callbacks. Only the
// Metal submitter touches the timing budget and command windows.
class AnePacing {
    using Clock=std::chrono::steady_clock;
    using Time=Clock::time_point;
    using Millis=std::chrono::duration<double,std::milli>;
public:
    enum class Stage {cross,encode,decode};

    void seed(const AneProfile& prior) {
        prior_=prior;
        active_power_=prior.active_watts;
        // Neutral sharing on the first recording. Relearn from real work
        // instead of inheriting the previous recording's last (hot) sample.
        // A saved endpoint already includes the previous run's upward
        // adjustments. Shrink toward fair sharing so they cannot compound.
        if (prior.encode_duty>0) encode_.store(std::lerp(.5,prior.encode_duty,.6));
        if (prior.decode_duty>0) decode_.store(std::lerp(2./3.,prior.decode_duty,.6));
    }
    bool seeded() const {return prior_.service_ms>0;}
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
                blend(prior_.tail_ms,tail),encode_.load(),decode_.load(),active_power_,interference()};
    }
    // The submitter owns the meter. Charge the cost of a sample against the
    // normal gap before the next command, never against its GPU duration.
    void start_meter() {
        meter_.poll();
        sampled_=Clock::now();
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
    double duty(Stage stage) const {
        if (stage==Stage::cross || !active_.load()) return 1;
        const double target=stage==Stage::encode ? encode_.load() : decode_.load();
        // The counter is optional and system-wide. Let a relative power
        // surge amplify a slowdown actually seen by the ANE.
        const double loss=slowdown_.load();
        if (busy_<=.35 || !active_power_) return std::max(target*.8,target-loss);
        const double ratio=watts_/busy_/active_power_;
        // A sustained system-wide slowdown can outlive any GPU burst. Bound
        // the temporary correction so the two engines do not stall together.
        // Share one learned power budget across stages. A lower active
        // power can refund a delay, but never requests more than the target.
        const double budget=(encode_.load()+decode_.load())/2;
        const double scaled=std::min(target,std::max(target*.9,budget/ratio));
        const double refund=std::min(loss,std::max(0.,1.-ratio)*target);
        return std::max(target*.8,scaled-loss+refund);
    }
    void before_submit(Stage stage) {
        stage_.store(stage);
        const auto now=Clock::now();
        const double left=budget_-Millis(now-finished_).count()-overrun_;
        overrun_=0;
        // Cross refills can spend much of the gap mapping new cache pages.
        // Carry unpaid time to the next command, without crediting GPU work.
        if (stage==Stage::cross) carried_=std::max(0.,left);
        else if (left>0 && active_.load()) {
            std::this_thread::sleep_for(Millis(left));
            const double slept=Millis(Clock::now()-now).count();
            wait_ms+=slept;
            overrun_=std::clamp(slept-left,0.,25.);
        }
        submitted_=Clock::now();
    }
    void completed(Stage stage,double gpu_ms) {
        finished_=Clock::now();
        windows.emplace_back(submitted_,finished_);
        if (stage==Stage::decode) decoded_ms+=gpu_ms;
        if (sampled_!=Time{}) {
            active_ms_+=gpu_ms;
            const double elapsed=Millis(finished_-sampled_).count();
            if (meter_.due(finished_)) {
                const auto sample=meter_.poll(finished_);
                observe_power(sample.value_or(0.),active_ms_/elapsed,elapsed);
                active_ms_=0;
                sampled_=finished_;
            }
        }
        const double host=std::max(0.,Millis(finished_-submitted_).count()-gpu_ms);
        budget_=std::max(0.,gpu_ms*(1/duty(stage)-1)+carried_-host);
        carried_=0;
    }

    std::vector<std::pair<Time,Time>> windows;
    double wait_ms=0,encoded_ms=0,decoded_ms=0;
    size_t encoded=0,encoded_rows=0,decoded=0,admitted=0;
    size_t samples=0,power_samples=0;
private:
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
        slowdown_.store(std::clamp(.4*loss,std::max(0.,old-.015),std::min(.08,old+.04)));
        const auto stage=stage_.load();
        if (stage==Stage::cross) return;
        const bool encoding=stage==Stage::encode;
        auto& n=encoding ? encode_intervals_ : decode_intervals_;
        auto& avg=encoding ? while_encoding_ : while_decoding_;
        avg+=(value-avg)/++n;
        auto& share=encoding ? encode_ : decode_;
        // Use actual production work as feedback. Change the budget slowly
        // under stable delivery and retreat when extra load loses throughput.
        const double confidence=seeded() ? 3. : 1.;
        const double step=(loss<.025 ? (encoding ? .005 : .004) : -std::min(.006,loss*.03))/(confidence+n/8.);
        share.store(std::clamp(share.load()+step,.3,.95));
    }
    std::atomic<bool> active_{false};
    std::atomic<Stage> stage_{Stage::cross};
    std::atomic<double> encode_{.5},decode_{2./3.},slowdown_{0};
    AneProfile prior_;
    size_t issued_=0,finished_decisions_=0,longest_=0,encode_intervals_=0,decode_intervals_=0;
    double baseline_=0,while_encoding_=0,while_decoding_=0,step_ms_=0,active_power_=0;
    GpuPower meter_;
    Time sampled_{};
    double watts_=0,busy_=0,active_ms_=0;
    Time last_{},older_{},submitted_{},finished_{};
    double mean_=0,smoothed_=0,budget_=0,overrun_=0,carried_=0;
};
}
