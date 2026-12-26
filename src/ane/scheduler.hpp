#pragma once
#include "ane/pacing.hpp"
#include "ane/marginal.hpp"
#include "audio/chunker.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <vector>

namespace flash {
using ScheduleClock=std::chrono::steady_clock;
using ScheduleWindow=std::pair<ScheduleClock::time_point,ScheduleClock::time_point>;

inline std::vector<ScheduleWindow> union_windows(std::vector<ScheduleWindow> windows) {
    std::sort(windows.begin(),windows.end());
    std::vector<ScheduleWindow> result;
    for (auto [begin,end]:windows) {
        if (begin>=end) continue;
        if (result.empty() || result.back().second<begin) result.emplace_back(begin,end);
        else result.back().second=std::max(end,result.back().second);
    }
    return result;
}

inline double overlap_ms(const std::vector<ScheduleWindow>& a,const std::vector<ScheduleWindow>& b) {
    const auto left=union_windows(a),right=union_windows(b);
    ScheduleClock::duration total{};
    for (size_t i=0,j=0;i<left.size() && j<right.size();) {
        const auto begin=std::max(left[i].first,right[j].first);
        const auto end=std::min(left[i].second,right[j].second);
        if (end>begin) total+=end-begin;
        if (left[i].second<right[j].second) ++i;
        else ++j;
    }
    return std::chrono::duration<double,std::milli>(total).count();
}

struct EncoderRates {
    double ane_ms=216,metal_ms=305,decode_ms=60;

    size_t pack(size_t pending,size_t ready,size_t inflight,size_t active,size_t free,
                size_t limit,bool eof) const {
        if (!pending) return 0;
        const auto remaining=(0.5*inflight+pending)*ane_ms;
        const auto decoder=(active+ready+inflight+pending)*decode_ms;
        if (remaining<=decoder) return 0;
        const auto k=std::clamp(size_t(std::ceil((remaining-decoder)/(ane_ms+metal_ms))),size_t(1),
                                std::min(limit,pending));
        return (!active || (k==limit && free>=limit) || (eof && free>=k)) ? k : 0;
    }
    struct Plan {
        double ane_left_ms,gpu_left_ms;
        size_t metal_left,grant;
        double gpu_watts=0,delivery_ms=0,encode_duty=0,decode_duty=0;
        double metal_ms=0,decode_ms=0,tail_ms=0,interference_ms=0,gain_ms=0;
    };

    // Both horizons start now. Moving one more segment off ANE saves one
    // delivery there and adds one paced encode on Metal. Every route decodes.
    Plan forecast(size_t pending,size_t ready,size_t inflight,size_t active,size_t free,
                  size_t limit,const AnePacing& pace,double rows=0) const {
        // No device timings are assumed. The initial pack is real work and
        // ANE continues to make progress while we wait for the first pairs.
        const double delivery=pace.delivery_ms();
        if (!pending || !delivery || !pace.metal_ms_row() || !rows) return {};
        const double encode_duty=pace.duty(AnePacing::Stage::encode);
        const double decode_duty=pace.duty(AnePacing::Stage::decode);
        const double metal=pace.metal_ms_row()*rows/encode_duty;
        const double decode=pace.decode_cost();
        // No representative sequence has ended yet. Only fill a second
        // pack if there is enough backlog to overlap it with the first wave.
        if (!decode && pending<2*limit) return {};
        const double partial=(pace.decoded+active)*decode-pace.decoded_ms;
        const double unfinished=std::clamp(partial,.15*active*decode,active*decode);
        const double gpu=((pending+ready+inflight)*decode+unfinished)/decode_duty;
        const double remaining=pending+.5*inflight;
        const double drain=active ? pace.tail_ms() : 0.;
        const double penalty=metal*pace.interference();
        const auto plan=marginal_plan({remaining,delivery,metal,gpu,drain,penalty,pending});
        const auto want=plan.count;
        auto grant=free ? std::min({want,limit,free+limit/2}) : 0;
        // Short probes can retire before the model is ready. Keep the
        // startup bound even when the decoder briefly goes idle.
        // A shared-resource stall slows ANE, but moving more work to Metal
        // would compound it. Keep the probe bound until deliveries recover.
        if (!pace.decoded || pace.admitted<active+free || !pace.can_expand())
            grant=pace.encoded>=2*limit ? 0 : std::min(grant,2*limit-pace.encoded);
        if (active) {
            // Limit the queue behind the decoder, including new ANE arrivals.
            const double slack=std::max(0.,free+.375*(active+free)-ready-.5*inflight);
            const auto seats=size_t(std::round(slack/(1+metal/delivery)));
            grant=std::min(grant,seats);
            const bool crowded=active>3*(active+free)/4;
            if (!pace.decoded && crowded) grant=0;
            if (crowded || pending<=active+free) grant=std::min(grant,(2*limit+2)/3);
            if (limit>=4 && (grant<2 || (grant<4 && grant<want))) grant=0;
        }
        return {plan.ane_left_ms,plan.gpu_left_ms,want,grant,pace.watts(),delivery,encode_duty,decode_duty,
                metal,decode,drain,penalty,plan.gain_ms};
    }
    static void observe(double& estimate,double sample) {
        if (sample>0 && std::isfinite(sample)) estimate+=0.20*(sample-estimate);
    }
};

struct EncoderJob {
    enum class Owner {pending,ane,gpu,gpu_retry,ready,delivered};
    enum class Route {adaptive,ane,metal};
    ChunkSpan span{};
    size_t index=0;
    uint32_t frames=0,rows=0;
    std::atomic<Owner> owner{Owner::pending};
    std::vector<float> features,encoded;
    Route route=Route::adaptive;
    bool used_ane=false,retried=false;
    ScheduleClock::time_point queued_at,claimed_at,work_start,work_end,ready_at;

    void transition(Owner from,Owner to) {
        if (!owner.compare_exchange_strong(from,to)) throw std::logic_error("duplicate encoder job ownership");
    }
};

class EncoderQueue {
public:
    using Job=std::shared_ptr<EncoderJob>;
    static constexpr size_t window=64;
    explicit EncoderQueue(size_t quota,bool loading=false,size_t max_ane_inflight=1,
                          EncoderRates rates={},bool replay=false,AnePacing* pacing=nullptr)
        : quota_(quota),max_ane_inflight_(max_ane_inflight),rates_(rates),loading_(loading),replay_(replay),
          pacing_(replay ? nullptr : pacing) {
        // Reserve the initial Metal pack even when shader compilation takes
        // longer than loading Core ML. A single-pack file stays on one route.
        initial_pack_=loading && pacing_;
    }

    bool wait_credit(std::stop_token stop) {
        std::unique_lock lock(mutex_);
        return signal_.wait(lock,stop,[&]{return live_<quota_;});
    }

    void enqueue(Job job) {
        std::lock_guard lock(mutex_);
        ++live_;
        job->queued_at=ScheduleClock::now();
        pending_.push_back(std::move(job));
        signal_.notify_all();
    }

    void finish_producer(std::exception_ptr failure={}) {
        std::lock_guard lock(mutex_);
        eof_=true;failure_=failure;
        signal_.notify_all();
    }

    Job claim_ane(std::stop_token stop) {
        std::unique_lock lock(mutex_);
        const auto find=[&]{return std::find_if(pending_.begin(),pending_.end(),[](const Job& job){
            return job->route!=EncoderJob::Route::metal && job->owner==EncoderJob::Owner::pending;
        });};
        if (!signal_.wait(lock,stop,[&]{return disabled_ || failure_ ||
            ((!initial_pack_ || (eof_ && pending_.empty())) && ane_inflight_<max_ane_inflight_ &&
             (find()!=pending_.end() || eof_));}) || disabled_ || failure_) return {};
        auto it=find();
        if (it==pending_.end()) return {};
        if (pacing_) {
            // Core ML has fixed-size inputs. Leave the shortest chunks for
            // Metal, which computes only valid rows. Bound reordering by index.
            const auto group=(*it)->index/window;
            for (auto j=it;j!=pending_.end() && (*j)->index/window==group;++j)
                if ((*j)->rows>(*it)->rows) it=j;
            pacing_->active(true);
        }
        auto job=std::move(*it);
        pending_.erase(it);
        job->transition(EncoderJob::Owner::pending,EncoderJob::Owner::ane);
        job->claimed_at=ScheduleClock::now();
        ++ane_inflight_;
        peak_ane_inflight_=std::max(peak_ane_inflight_,ane_inflight_);
        signal_.notify_all();
        return job;
    }

    std::vector<Job> claim_gpu(size_t limit,bool concurrent,size_t active,size_t free,
                               EncoderRates::Plan* forecast=nullptr) {
        std::lock_guard lock(mutex_);
        if (failure_) std::rethrow_exception(failure_);
        EncoderRates::Plan plan{};
        const auto count=gpu_pack(limit,concurrent,active,free,&plan);
        if (initial_pack_ && count) {
            initial_pack_=false;
            signal_.notify_all();
        }
        if (forecast) *forecast=plan;
        std::vector<Job> selected;
        if (pacing_ && count && !disabled_) {
            // At high occupancy, allow the last partial cohort to compete
            // for Metal before the next two encoder submissions.
            const bool crowded=active>3*(active+free)/4;
            const bool tail=eof_ && pending_.size()<=window+(crowded ? 2*limit : 0);
            std::sort(pending_.begin(),pending_.end(),[tail](const Job& a,const Job& b) {
                if (tail && a->frames!=b->frames) return a->frames<b->frames;
                if (!tail && a->index/window!=b->index/window) return a->index/window<b->index/window;
                return a->rows!=b->rows ? a->rows<b->rows : a->index<b->index;
            });
            // After the last projected Metal pack, start the longer ANE
            // segments first so shorter decodes can drain at the end.
            // A full sorting window may still contain several later packs.
            // Commit only the drain, leaving earlier estimates revisable.
            if (tail && count==plan.metal_left && pending_.size()-count<=2*limit) {
                committed_tail_=true;
                std::reverse(pending_.begin()+count,pending_.end());
            }
        }
        for (auto it=pending_.begin();selected.size()<count && it!=pending_.end();) {
            if (!gpu_eligible(*it)) {++it;continue;}
            auto job=std::move(*it);
            it=pending_.erase(it);
            const auto old=job->owner.load();
            if (old!=EncoderJob::Owner::pending && old!=EncoderJob::Owner::gpu_retry)
                throw std::logic_error("invalid GPU encoder claim");
            job->transition(old,EncoderJob::Owner::gpu);
            job->claimed_at=ScheduleClock::now();
            selected.push_back(std::move(job));
        }
        return selected;
    }

    void finish(Job job,EncoderJob::Owner executor) {
        std::lock_guard lock(mutex_);
        job->transition(executor,EncoderJob::Owner::ready);
        if (executor==EncoderJob::Owner::ane) {
            if (pacing_) {
                // The final unpaired callback can take a fraction of a full
                // pair. Keep it out of the next transcription's baseline.
                if (max_ane_inflight_==1 || ane_inflight_>1 || !eof_ || !pending_.empty())
                    pacing_->observe(job->work_start,job->work_end,max_ane_inflight_);
            } else {
                const auto begin=std::max(job->work_start,last_ane_end_);
                EncoderRates::observe(rates_.ane_ms,std::chrono::duration<double,std::milli>(job->work_end-begin).count());
                last_ane_end_=std::max(last_ane_end_,job->work_end);
            }
            end_ane();
        }
        job->used_ane=executor==EncoderJob::Owner::ane;
        job->ready_at=ScheduleClock::now();
        std::vector<float>().swap(job->features);
        ready_.emplace(job->index,std::move(job));
        signal_.notify_all();
    }

    void retry_on_gpu(Job job) {
        std::lock_guard lock(mutex_);
        job->transition(EncoderJob::Owner::ane,EncoderJob::Owner::gpu_retry);
        job->retried=true;
        retry_.push_back(std::move(job));
        disabled_=true;
        if (pacing_) pacing_->active(false);
        end_ane();
        signal_.notify_all();
    }

    void disable_ane() {
        std::lock_guard lock(mutex_);
        disabled_=true;
        loading_=false;
        if (pacing_) pacing_->active(false);
        signal_.notify_all();
    }

    void ane_loaded() {
        std::lock_guard lock(mutex_);
        loading_=false;
        signal_.notify_all();
    }

    void await_supply(size_t limit,bool concurrent,size_t free) {
        std::unique_lock lock(mutex_);
        signal_.wait(lock,[&]{return failure_ || !ready_.empty() ||
            gpu_pack(limit,concurrent,0,free) ||
            (eof_ && pending_.empty() && !ane_inflight_);});
        if (failure_) std::rethrow_exception(failure_);
    }

    void note_metal(double service_ms) {
        std::lock_guard lock(mutex_);
        EncoderRates::observe(rates_.metal_ms,service_ms);
    }

    void note_decode(double service_ms) {
        std::lock_guard lock(mutex_);
        EncoderRates::observe(rates_.decode_ms,service_ms);
    }

    size_t peak_ane_inflight() {
        std::lock_guard lock(mutex_);
        return peak_ane_inflight_;
    }

    bool drained() {
        std::lock_guard lock(mutex_);
        if (failure_) std::rethrow_exception(failure_);
        return eof_ && pending_.empty() && ready_.empty() && !ane_inflight_;
    }

    std::vector<Job> take_ready(size_t count) {
        std::lock_guard lock(mutex_);
        if (failure_) std::rethrow_exception(failure_);
        std::vector<Job> result;
        while (result.size()<count && !ready_.empty()) {
            auto job=std::move(ready_.begin()->second);ready_.erase(ready_.begin());
            job->transition(EncoderJob::Owner::ready,EncoderJob::Owner::delivered);
            result.push_back(std::move(job));
        }
        return result;
    }

    void retire() {
        std::lock_guard lock(mutex_);
        if (!live_) throw std::logic_error("invalid encoder queue retirement");
        --live_;
        signal_.notify_all();
    }

private:
    void end_ane() {
        if (!ane_inflight_) throw std::logic_error("invalid ANE completion");
        if (--ane_inflight_==0) {
            if (pacing_ && pending_.empty()) pacing_->active(false);
            for (auto& job:retry_) pending_.push_front(std::move(job));
            retry_.clear();
        }
    }

    bool gpu_eligible(const Job& job) const {
        return disabled_ || job->route!=EncoderJob::Route::ane;
    }

    size_t gpu_pack(size_t limit,bool concurrent,size_t active,size_t free,
                    EncoderRates::Plan* forecast=nullptr) const {
        if (pending_.empty()) return 0;
        if (disabled_) return std::min(limit,pending_.size());
        if (committed_tail_ || (!concurrent && !replay_)) return 0;
        if (replay_) {
            const auto pending=size_t(std::count_if(pending_.begin(),pending_.end(),[&](const Job& job){return gpu_eligible(job);}));
            return (!active || pending>=limit || eof_) ? std::min(limit,pending) : 0;
        }
        // Loading time is not an ANE service sample. Allow a single real
        // probe pack, then let the marginal plan choose further offloads.
        if (pacing_ && loading_ && !initial_pack_) return 0;
        if (loading_ || initial_pack_) {
            const size_t first=pacing_ ? std::min(quota_,std::max(limit,window)) : limit;
            return pending_.size()>=first || eof_ ? std::min(limit,pending_.size()) : 0;
        }
        if (pacing_) {
            // The next eligible pack is selected by length below. Estimate
            // its work from the front of the already length-ordered window.
            const auto n=std::min(limit,pending_.size());
            double rows=0;
            for (size_t i=0;i<n;++i) rows+=pending_[i]->rows;
            const auto plan=rates_.forecast(pending_.size(),ready_.size(),ane_inflight_,active,free,limit,*pacing_,rows/n);
            if (forecast) *forecast=plan;
            return plan.grant;
        }
        return rates_.pack(pending_.size(),ready_.size(),ane_inflight_,active,free,limit,eof_);
    }

    std::mutex mutex_;
    std::condition_variable_any signal_;
    std::deque<Job> pending_;
    std::vector<Job> retry_;
    std::map<size_t,Job> ready_;
    std::exception_ptr failure_;
    size_t quota_,max_ane_inflight_,live_=0,ane_inflight_=0,peak_ane_inflight_=0;
    EncoderRates rates_;
    ScheduleClock::time_point last_ane_end_{};
    bool eof_=false,disabled_=false,initial_pack_=false,committed_tail_=false,loading_,replay_;
    AnePacing* pacing_;
};
}
