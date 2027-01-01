#include "ane/pacing.hpp"
#include "pace/pressure.hpp"
#include "test.hpp"

using flash::AnePacing;
using Stage=AnePacing::Stage;

static void attribution() {
    siliconpace::Pressure detector;
    sp_pace_sample s{.1,12,100,10,70,20,.2,0,.7,0,0};
    CHECK(detector.update(s)==0);
    // A single very low CPU sample followed by normal background traffic.
    s.cpu_dcs_gbps=1;
    detector.update(s);
    s.cpu_dcs_gbps=12;s.dcs_gbps=40;
    CHECK(!detector.update(s) && !detector.update(s));
    s.cpu_dcs_gbps=10;
    // Our own Metal work and a subsequent deliberate idle period.
    s.gpu_dcs_gbps=110;
    s.dcs_gbps=140;
    CHECK(!detector.update(s) && !detector.update(s));
    s.own_gpu_fraction=.1;
    s.gpu_dcs_gbps=10;
    s.dcs_gbps=40;
    CHECK(!detector.update(s) && !detector.update(s));
    // Other GFX traffic remains high while our queue is quiet.
    s.gpu_dcs_gbps=80;
    s.dcs_gbps=110;
    CHECK(!detector.update(s));
    CHECK(detector.update(s)==SP_PACE_GPU_DCS);
    s.own_gpu_fraction=-1; // No timestamps, as with MLX.
    CHECK(detector.update(s) && detector.update(s));
    CHECK(!detector.update(s) && !detector.update(s));

    s.cpu_dcs_gbps=65;
    s.dcs_gbps=165;
    s.process_cores=2; // Our own CPU front end.
    CHECK(!detector.update(s) && !detector.update(s));
    s.process_cores=.2;
    CHECK(!detector.update(s));
    CHECK(detector.update(s)==SP_PACE_CPU_DCS);
    s.foreground_cores=.75;
    detector.update(s);
    CHECK(detector.update(s)==(SP_PACE_CPU_DCS|SP_PACE_FOREGROUND));
    s.thermal_state=2;
    CHECK(detector.update(s)&SP_PACE_THERMAL);
}

static void existing_load() {
    // CPU traffic already dominates when the transcription starts.
    sp_pace_sample s{.1,9,145,101,35,8,.2,0,.5,0,0};
    siliconpace::Pressure detector;
    CHECK(!detector.update(s));
    CHECK(detector.update(s)==SP_PACE_CPU_DCS);
    s.cpu_dcs_gbps=12;s.dcs_gbps=55;
    detector.update(s);detector.update(s);
    CHECK(!detector.update(s));
    // A change in share due solely to our own idle time must not retrigger.
    s.own_gpu_fraction=.05;s.gpu_dcs_gbps=2;s.ane_dcs_gbps=0;s.dcs_gbps=16;
    CHECK(!detector.update(s) && !detector.update(s));
}

static void slicing() {
    AnePacing pace;
    CHECK(pace.decode_slice(8,31)==8);
    CHECK(pace.decode_slice(8,32)==4);
    CHECK(pace.decode_slice(8,48)==2);
    CHECK(pace.decode_slice(1,64)==1);
    CHECK(pace.decode_slice(16,1)==16);
    sp_pace_sample s{.1,-1,-1,-1,-1,-1,-1,-1,-1,0,SP_PACE_FOREGROUND};
    pace.observe_sample(s);
    CHECK(pace.yielding() && pace.duty(Stage::decode)<1);
    CHECK(pace.decode_slice(8,12)==4 && pace.decode_slice(4,32)==2);
    s.pressure=0;
    pace.observe_sample(s);
    CHECK(!pace.yielding() && pace.decode_slice(8,12)==8);
    pace.observe_power(10,.5,600);
    pace.observe_power(14,.5,600);
    CHECK(pace.decode_slice(8,12)==4);
    pace.observe_power(22,.5,600);
    CHECK(pace.decode_slice(8,12)==2);
    // A prime-sized logical wave still executes exactly its requested steps.
    uint32_t left=13;
    for (int i=0;i<7;++i) left-=pace.decode_slice(left,12);
    CHECK(left==0 && pace.stats.slices[1]==2);
}

static void modes() {
    AnePacing eco(SP_PACE_ECO),balanced,max(SP_PACE_MAX);
    eco.active(true);balanced.active(true);max.active(true);
    CHECK(eco.duty(Stage::decode)==balanced.duty(Stage::decode));
    CHECK(!balanced.yielding() && balanced.decode_slice(8,1)==4);
    balanced.active(false);
    CHECK(balanced.duty(Stage::decode)==1 && balanced.decode_slice(8,1)==8);
    CHECK(eco.duty(Stage::decode)<balanced.duty(Stage::decode));
    balanced.active(true);
    CHECK(eco.decode_slice(8,1)==4);
    sp_pace_sample s{.1,-1,-1,-1,-1,-1,-1,-1,-1,0,SP_PACE_CPU_DCS};
    balanced.observe_sample(s);
    max.observe_sample(s);
    CHECK(balanced.duty(Stage::encode)<max.duty(Stage::encode));
    CHECK(!max.yielding() && max.decode_slice(8,1)==8);
    s.pressure=SP_PACE_THERMAL;
    max.observe_sample(s);
    CHECK(max.yielding() && max.decode_slice(8,1)==2);
    AnePacing metal(SP_PACE_BALANCED,false);
    CHECK(!metal.adaptive() && metal.decode_slice(8,32)==8);
    metal.observe_sample(s);
    CHECK(metal.duty(Stage::encode)==.5 && !metal.adaptive());
}

static void resident_max_feedback() {
    using namespace std::chrono;
    sp_pace_sample sample{.1,8,40,2,24,14,.6,0,0,0,0};
    for (bool reused:{false,true}) {
        AnePacing pace(SP_PACE_MAX,true,reused);
        pace.active(true);
        pace.observe_sample(sample);
        auto end=steady_clock::now();
        auto deliver=[&](int ms) {
            const auto start=end;
            end+=milliseconds(ms);
            pace.observe(start,end,1);
        };
        CHECK(pace.duty(Stage::encode)<1);
        for (int i=0;i<6;++i) deliver(170);
        CHECK((pace.duty(Stage::encode)==1)==reused);
        CHECK(pace.can_expand());
        if (!reused) continue;
        sample.pressure=SP_PACE_GPU_DCS;
        pace.observe_sample(sample);
        CHECK(pace.duty(Stage::decode)<=.65 && !pace.can_expand());
        sample.pressure=0;
        pace.observe_sample(sample);
        for (int i=0;i<25;++i) {
            deliver(230);
            CHECK(pace.duty(Stage::decode)<=.8 && !pace.can_expand());
        }
        for (int i=0;i<10;++i) deliver(170);
        CHECK(pace.duty(Stage::decode)==1 && pace.can_expand());
        auto crowded=sample;
        crowded.cpu_dcs_gbps=90;
        pace.observe_sample(crowded);
        CHECK(!pace.can_expand() && pace.duty(Stage::encode)<1);
        for (int i=0;i<6;++i) pace.observe_sample(sample);
        CHECK(pace.can_expand());
        sample.thermal_state=1;
        pace.observe_sample(sample);
        CHECK(pace.duty(Stage::decode)<1);
    }
}

static void meter_lifecycle() {
    { flash::SessionMeter abandoned; } // Early exit before the first dispatch.
    flash::SessionMeter session;
    AnePacing cli;
    cli.start_meter(session,false);
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while (!session.poll() && std::chrono::steady_clock::now()<deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    auto* meter=session.poll();
    CHECK(meter);
    cli.before_submit(Stage::encode);
    std::this_thread::sleep_for(std::chrono::milliseconds(110));
    cli.completed(Stage::encode,1);
    CHECK(cli.stats.samples==1);
    std::this_thread::sleep_for(std::chrono::milliseconds(110));
    AnePacing worker;
    worker.start_meter(session,true);
    CHECK(session.poll()==meter);
    sp_pace_sample sample{};
    CHECK(!sp_pace_read(meter,0,&sample));
}

int main() {
    meter_lifecycle();
    attribution();
    existing_load();
    slicing();
    modes();
    resident_max_feedback();
}
