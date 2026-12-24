#include "ane/profile.hpp"
#include "test.hpp"
#include <sys/wait.h>

using namespace flash;

int main() {
    Temp home;
    const auto current=home.dir/".cache/siliconpace/pacetranscribe";
    const auto previous=home.dir/".cache/flashasr";
    CHECK(app_cache(home.dir)==current);
    std::filesystem::create_directories(previous);
    CHECK(app_cache(home.dir)==previous);
    std::filesystem::create_directories(current);
    CHECK(app_cache(home.dir)==current);

    Temp cache;
    CHECK(unsetenv("PACETRANSCRIBE_ANE_PROFILE_DIR")==0);
    CHECK(setenv("FLASHASR_ANE_PROFILE_DIR",cache.dir.c_str(),1)==0);
    const AneProfile first{180,25,8,11,.55,.7,23,.15};
    const AneProfileStore store("full.q8-2");
    CHECK(store.load().service_ms==0);
    const auto child=fork();
    CHECK(child>=0);
    if (!child) {
        AneProfileStore("full.q8-2",cache.dir).save(first);
        _exit(0);
    }
    int status;
    CHECK(waitpid(child,&status,0)==child && status==0);
    const auto learned=store.load();
    CHECK(learned.service_ms==180 && learned.metal_ms_row==25 && learned.decode_ms==8 &&
          learned.tail_ms==11 && learned.encode_duty==.55 && learned.decode_duty==.7 &&
          learned.active_watts==23 && learned.interference==.15);
    CHECK(AneProfileStore("full.q4-2").load().service_ms==0);

    auto next=first;
    next.service_ms=170;
    next.encode_duty=1.1;
    store.save(next);
    CHECK(store.load().service_ms==180);
    next.encode_duty=.62;
    store.save(next);
    CHECK(store.load().service_ms==170);

    const auto path=std::filesystem::directory_iterator(cache.dir)->path();
    const AneProfileStore blocked("full.q8-2",path);
    blocked.save(first);
    CHECK(blocked.load().service_ms==0 && store.load().service_ms==170);
    // Reject unknown versions, bit flips in the observations, and torn records.
    std::fstream(path,std::ios::in|std::ios::out|std::ios::binary).put(2);
    CHECK(store.load().service_ms==0);
    store.save(first);
    std::fstream(path,std::ios::in|std::ios::out|std::ios::binary).seekp(8).put(1);
    CHECK(store.load().service_ms==0);
    std::filesystem::resize_file(path,12);
    CHECK(store.load().service_ms==0);
    CHECK(setenv("PACETRANSCRIBE_ANE_PROFILE_DIR","",1)==0);
    store.save(first);
    CHECK(AneProfileStore("full.q8-2").load().service_ms==0);
}
