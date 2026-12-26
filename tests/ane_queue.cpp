#include "ane/scheduler.hpp"
#include "test.hpp"
#include <latch>
#include <thread>

using namespace flash;
using Owner=EncoderJob::Owner;

namespace {
auto job(size_t index) {
    auto result=std::make_shared<EncoderJob>();
    result->index=index;
    return result;
}

void drain_and_retry() {
    EncoderQueue queue(3,false,2);
    auto first=job(0),second=job(1);
    queue.enqueue(first);
    queue.enqueue(second);
    CHECK(queue.claim_ane({})==first);
    std::latch claimed(1),complete(1);
    std::jthread worker([&](std::stop_token stop) {
        auto current=queue.claim_ane(stop);
        CHECK(current==second);
        claimed.count_down();
        complete.wait();
        queue.finish(current,Owner::ane);
        CHECK(!queue.claim_ane(stop));
    });
    claimed.wait();
    CHECK(queue.peak_ane_inflight()==2);
    queue.finish_producer();
    queue.retry_on_gpu(first);
    CHECK(first->owner==Owner::gpu_retry);
    CHECK(!queue.drained());
    CHECK(queue.claim_gpu(2,true,0,2).empty());
    CHECK(!queue.claim_ane({}));
    complete.count_down();
    worker.join();

    CHECK(queue.claim_gpu(2,false,0,2)==std::vector{first});
    CHECK(queue.claim_gpu(2,false,0,2).empty());
    queue.finish(first,Owner::gpu);
    CHECK((queue.take_ready(2)==std::vector{first,second}));
    CHECK(first->retried && !first->used_ane && second->used_ane);
    queue.retire();
    queue.retire();
    CHECK(queue.drained());
}

void loading_and_replay() {
    EncoderQueue loading(4,true);
    auto first=job(0),second=job(1),third=job(2);
    loading.enqueue(first);
    CHECK(loading.claim_gpu(2,true,0,4).empty());
    CHECK(loading.claim_gpu(1,false,0,4).empty());
    CHECK(loading.claim_gpu(1,true,0,4)==std::vector{first});
    loading.finish(first,Owner::gpu);
    loading.enqueue(second);loading.enqueue(third);
    // A ready chunk must leave the remaining decoder credits available to Metal.
    CHECK((loading.claim_gpu(2,true,1,3)==std::vector{second,third}));
    loading.finish(second,Owner::gpu);
    loading.finish(third,Owner::gpu);
    CHECK((loading.take_ready(4)==std::vector{first,second,third}));
    for (size_t i=0;i<3;++i) loading.retire();
    loading.finish_producer();
    CHECK(loading.drained());

    EncoderQueue replay(2,false,1,{},true);
    auto ane=job(0),metal=job(1);
    ane->route=EncoderJob::Route::ane;
    metal->route=EncoderJob::Route::metal;
    replay.enqueue(ane);replay.enqueue(metal);
    CHECK(replay.claim_gpu(2,true,0,2)==std::vector{metal});
    CHECK(replay.claim_ane({})==ane);
    replay.finish_producer();
    replay.finish(metal,Owner::gpu);
    replay.finish(ane,Owner::ane);
    CHECK((replay.take_ready(2)==std::vector{ane,metal}));
    replay.retire();replay.retire();
    CHECK(replay.drained());
}

void adaptive_pacing() {
    using Stage=AnePacing::Stage;
    using std::chrono::milliseconds;
    AnePacing pace;
    CHECK(pace.duty(Stage::encode)==1);
    pace.active(true);
    auto t=ScheduleClock::time_point(milliseconds(1000));
    auto pair=[&](int span) {
        t+=milliseconds(span);
        pace.observe(t-milliseconds(span),t,2);
        pace.observe(t-milliseconds(span-30),t+milliseconds(30),2);
    };
    for (int n=0;n<5;++n) pair(390);
    near(pace.service_ms(),195.,.2);
    const auto fast=pace.duty(Stage::decode);
    const auto fast_encode=pace.duty(Stage::encode);
    CHECK(fast>0 && fast<1 && pace.samples==8);
    for (int n=0;n<4;++n) pair(570);
    CHECK(pace.duty(Stage::encode)<fast_encode);
    CHECK(pace.duty(Stage::decode)<fast);
    const auto seen=pace.samples;
    pace.observe(t-milliseconds(1),t,2); // out-of-order callback
    t+=milliseconds(3000);
    pair(390); // queue refill
    CHECK(pace.samples==seen);
    for (int n=0;n<20;++n) pair(390);
    near(pace.duty(Stage::decode),fast,.001);
    pace.active(false);
    CHECK(pace.duty(Stage::decode)==1);

    EncoderQueue queue(64,true,2,{},false,&pace);
    auto a=job(0),b=job(1),c=job(2),d=job(3);
    a->rows=430;b->rows=390;c->rows=420;d->rows=390;
    queue.enqueue(a);queue.enqueue(b);queue.enqueue(c);queue.enqueue(d);
    CHECK(queue.claim_gpu(2,true,0,32).empty());
    queue.finish_producer();
    CHECK((queue.claim_gpu(2,true,0,32)==std::vector{b,d}));
    CHECK(queue.claim_ane({})==a && pace.duty(Stage::encode)<1);
    queue.retry_on_gpu(a);
    CHECK(pace.duty(Stage::encode)==1);
    CHECK((queue.claim_gpu(2,true,0,32)==std::vector{a,c}));
}

void finish_estimates() {
    AnePacing pace;
    pace.active(true);
    EncoderRates rate;
    auto forecast=[&](size_t pending=80,size_t ready=0,size_t active=20,double rows=400) {
        return rate.forecast(pending,ready,2,active,64-active,10,pace,rows);
    };
    CHECK(forecast().grant==0);
    pace.seed({.service_ms=200});
    CHECK(forecast().grant==0);
    pace.encoded=10;pace.encoded_rows=4000;pace.encoded_ms=2000;
    CHECK(forecast().grant==10 && forecast(14).grant==0);

    AneProfile prior{.service_ms=200,.decode_ms=40,.tail_ms=600};
    pace.seed(prior);
    const auto plan=forecast();
    CHECK(plan.grant==10 && plan.metal_left>plan.grant);
    near(plan.ane_left_ms,200.*(81-plan.metal_left),.01);
    CHECK(forecast(80,12).metal_left<plan.metal_left);
    CHECK(forecast(80,0,60).grant==0); // Wait for space in the first wave.
    CHECK(forecast(80,0,20,200).metal_left>plan.metal_left);
    pace.seed({.service_ms=270,.decode_ms=40,.tail_ms=600});
    CHECK(forecast().metal_left>plan.metal_left);
    pace.seed(prior);
    pace.encoded+=10;pace.encoded_rows+=4000;pace.encoded_ms+=4000;
    const auto slower=forecast();
    near(slower.metal_ms,1.5*plan.metal_ms,.01);
    CHECK(slower.metal_left<plan.metal_left && slower.grant==0);
    pace.decoded=8;pace.decoded_ms=40.*8;
    pace.admitted=20;
    CHECK(forecast().grant==0 && forecast(80,0,0).grant==0);
    pace.admitted=64;
    CHECK(forecast().grant>0);
    const auto early=forecast(48,0,60);
    pace.decoded_ms+=40.*44;
    const auto later=forecast(48,0,60);
    CHECK(later.metal_left>early.metal_left && later.grant<=7);
    CHECK(forecast(2,8,60).grant==0);
}

void shared_delivery_rate() {
    using namespace std::chrono;
    AnePacing pace;
    EncoderQueue q(128,false,2,{},false,&pace);
    pace.encoded=10;pace.encoded_rows=4000;pace.encoded_ms=2000;
    for (int n=0;n<90;++n) {
        auto chunk=job(n);
        chunk->rows=400;
        q.enqueue(chunk);
    }
    q.finish_producer();
    const auto epoch=ScheduleClock::time_point(seconds(1));
    for (int i=0;i<5;++i) {
        auto a=q.claim_ane({}),b=q.claim_ane({});
        a->work_start=b->work_start=epoch+milliseconds(390*i);
        a->work_end=a->work_start+milliseconds(360);
        b->work_end=b->work_start+milliseconds(390);
        q.finish(a,Owner::ane);
        q.finish(b,Owner::ane);
    }
    EncoderRates::Plan plan{};
    auto gpu=q.claim_gpu(10,true,12,52,&plan);
    CHECK(gpu.size()==plan.grant && plan.grant>0);
    near(plan.ane_left_ms/(80-plan.metal_left),pace.service_ms(),.001);
    near(pace.service_ms(),195.,.2);
}

void final_pack() {
    AnePacing pace;
    pace.active(true);
    EncoderQueue q(64,false,2,{},false,&pace);
    pace.seed({.service_ms=200,.metal_ms_row=.5,.decode_ms=40});
    // A transiently expensive decode estimate can predict the last pack
    // more than a full decode wave before the ANE actually finishes.
    EncoderQueue long_tail(64,false,2,{},false,&pace);
    for (size_t i=0;i<50;++i) {
        auto j=job(i);j->rows=400;j->frames=3200;
        long_tail.enqueue(j);
    }
    long_tail.finish_producer();
    EncoderRates::Plan early{};
    auto first=long_tail.claim_gpu(10,true,0,64,&early);
    CHECK(!first.empty() && first.size()==early.metal_left);
    pace.seed({.service_ms=400,.metal_ms_row=.3,.decode_ms=30});
    CHECK(!long_tail.claim_gpu(10,true,0,64).empty());
    pace.seed({.service_ms=200,.metal_ms_row=.5,.decode_ms=40});
    // Simulate a final group straddling two windows. GPU takes the
    // shortest clips. Long clips need time to decode after ANE finishes.
    for (size_t i=0;i<14;++i) {
        auto j=job(60+i);
        j->rows=380+i;
        j->frames=j->rows*8;
        q.enqueue(j);
    }
    q.finish_producer();
    EncoderRates::Plan plan{};
    auto gpu=q.claim_gpu(10,true,0,64,&plan);
    CHECK(!gpu.empty() && gpu.size()==plan.metal_left);
    CHECK(gpu.front()->index==60 && q.claim_ane({})->index==73);
    pace.seed({.service_ms=500,.metal_ms_row=.2,.decode_ms=20});
    CHECK(q.claim_gpu(10,true,0,64).empty());
    q.disable_ane();
    CHECK(!q.claim_gpu(10,true,0,64).empty());
}

void power_feedback() {
    using namespace std::chrono;
    using Stage=AnePacing::Stage;
    auto feedback=[](int scale,double watts,double busy) {
        AnePacing pace;
        pace.active(true);
        pace.before_submit(Stage::decode);
        auto now=ScheduleClock::time_point(seconds(1));
        auto sample=[&](int ms) {
            auto end=now+milliseconds(ms*scale);
            pace.observe(now,end,1);
            now=end;
        };
        for (int i=0;i<8;++i) sample(210);
        near(pace.service_ms(),210.*scale,.01);
        const auto base=pace.duty(Stage::decode);
        pace.observe_power(watts,.5,600);
        pace.observe_power(2.5*watts*busy,busy,600);
        const auto surge=pace.duty(Stage::decode);
        CHECK(surge<base && surge>=.9*base);
        for (int i=0;i<4;++i) sample(315);
        const auto limited=pace.duty(Stage::decode);
        const auto measured=pace.delivery_ms();
        CHECK(measured>210*scale);
        pace.observe_power(0,.5,600);
        const auto fallback=pace.duty(Stage::decode);
        CHECK(pace.watts()==0 && pace.delivery_ms()==measured);
        CHECK(limited<surge && limited<fallback && fallback<base);
        return limited;
    };
    near(feedback(1,18,.5),feedback(3,180,.8),.001);

    AnePacing pace;
    // A slow Core ML load must not grant multiple speculative packs,
    // even with a profile left by a much slower recording.
    AnePacing seeded;
    seeded.seed({.service_ms=320,.metal_ms_row=.35,.decode_ms=35});
    EncoderQueue during_load(64,true,2,{},false,&seeded);
    for (size_t i=0;i<64;++i) during_load.enqueue(job(i));
    CHECK(during_load.claim_gpu(10,true,0,64).size()==10);
    CHECK(during_load.claim_gpu(10,true,10,54).empty());
    during_load.finish_producer();
    CHECK(during_load.claim_gpu(10,true,10,54).empty());
    during_load.ane_loaded();
    CHECK(during_load.claim_ane({}));

    // Loading Core ML early must not change a single-pack recording's route.
    EncoderQueue q(64,true,2,{},false,&pace);
    q.ane_loaded();
    for (size_t i=0;i<4;++i) q.enqueue(job(i));
    q.finish_producer();
    CHECK(q.claim_gpu(10,true,0,64).size()==4);
    CHECK(!q.claim_ane({}));
}

void quantized_pacing() {
    using namespace std::chrono;
    using Stage=AnePacing::Stage;
    Tensor fused{"qkv",{32,64},WeightType::q8_0,0,34*64};
    MatrixTraffic q8;
    q8.add({&fused,0,32});
    q8.add({&fused,32,16});
    q8.add({&fused,48,16});
    CHECK(q8.bytes==fused.bytes && q8.fp16==64*64);
    const MatrixTraffic fp16{q8.fp16,q8.fp16};
    auto exercise=[&](int scale) {
        AnePacing pace;
        pace.configure_traffic(q8,fp16);
        pace.active(true);
        pace.before_submit(Stage::encode);
        CHECK(pace.encoder_bytes()==fused.bytes && pace.decoder_bytes()==fp16.bytes);
        auto t=ScheduleClock::time_point(seconds(1));
        auto sample=[&](int ms) {
            auto end=t+milliseconds(ms*scale);
            pace.observe(t,end,1);
            t=end;
        };
        const auto base=pace.duty(Stage::encode);
        CHECK(base>sp_pace_budget(SP_PACE_ECO,0)*fp16.initial_duty(.5));
        near(pace.duty(Stage::decode),sp_pace_budget(SP_PACE_ECO,0)*2./3.,.001);
        for (int i=0;i<100;++i) sample(200);
        near(pace.duty(Stage::encode),base,.001);
        pace.observe_power(10*scale,.5,600);
        pace.observe_power(15*scale,.5,600);
        CHECK(pace.duty(Stage::encode)<base);
        pace.observe_power(0,.5,600);
        near(pace.duty(Stage::encode),base,.001);
        for (int i=0;i<4;++i) sample(300);
        const auto reduced=pace.duty(Stage::encode);
        CHECK(reduced<base && pace.delivery_ms()>200*scale);
        for (int i=0;i<24;++i) sample(200);
        near(pace.duty(Stage::encode),base,.001);
        pace.active(false);
        CHECK(pace.duty(Stage::encode)==1);
        return reduced;
    };
    near(exercise(1),exercise(3),.001);

    // A burst changes only the overlapping commands. Neither cross setup
    // nor an unpaced tail should raise the saved share back toward 100%.
    AnePacing pace;
    pace.configure_traffic(q8,fp16);
    pace.active(true);
    const auto initial=pace.duty(Stage::encode);
    pace.observe_power(10,.5,600);
    pace.observe_power(20,.5,600);
    const auto limited=pace.duty(Stage::encode);
    pace.before_submit(Stage::encode);
    pace.completed(Stage::encode,2);
    pace.active(false);
    pace.before_submit(Stage::decode);
    pace.completed(Stage::decode,30);
    pace.retired(1);
    const auto profile=pace.profile(1);
    near(profile.encode_duty*sp_pace_budget(SP_PACE_ECO,0),limited,.001);
    near(profile.decode_duty,2./3.,.001);
    AnePacing next;
    next.configure_traffic(q8,fp16);
    next.seed(profile);
    next.active(true);
    CHECK(limited<next.duty(Stage::encode) && next.duty(Stage::encode)<initial);
}

void cutoff_and_overlap() {
    const EncoderRates rates;
    CHECK(rates.pack(2,0,1,10,14,8,true)==0);
    CHECK(rates.pack(64,0,0,16,8,8,false)==8);
    CHECK(rates.pack(64,0,0,22,2,8,false)==0);
    CHECK(rates.pack(3,0,0,0,24,8,false)==1);
    CHECK(rates.pack(8,0,0,1,7,8,true)==3);
    CHECK(rates.pack(8,0,0,1,7,8,false)==0);
    auto ms=[](int64_t value){return ScheduleClock::time_point(std::chrono::milliseconds(value));};
    const std::vector<ScheduleWindow> ane{{ms(5),ms(15)},{ms(0),ms(10)},{ms(20),ms(22)}};
    const std::vector<ScheduleWindow> gpu{{ms(4),ms(12)},{ms(6),ms(21)}};
    CHECK(overlap_ms(ane,gpu)==12);
    CHECK(overlap_ms(ane,{})==0);
}
}

int main() {
    drain_and_retry();
    loading_and_replay();
    adaptive_pacing();
    finish_estimates();
    shared_delivery_rate();
    power_feedback();
    quantized_pacing();
    final_pack();
    cutoff_and_overlap();
    EncoderQueue cancelled(1);
    std::jthread worker([&](std::stop_token stop){CHECK(!cancelled.claim_ane(stop));});
    worker.request_stop();
    worker.join();
}
