#include "output/writers.hpp"
#include "test.hpp"
#include <fstream>
using namespace flash;
namespace {
std::string read(const std::filesystem::path& path) {
    std::ifstream f(path,std::ios::binary);
    CHECK(f);
    return {std::istreambuf_iterator<char>(f),{}};
}
}
int main() {
    Temp tmp;
    const auto yes=tmp.dir/"yes",no=tmp.dir/"no";
    for (bool emit:{true,false}) {
        Writers writer(emit ? yes : no,"https://www.youtube.com/watch?v=abc&t=11&foo=bar#note",emit);
        writer.push({0,16000},"你好");
        writer.push({16000,32000},"");
        writer.push({32000,48000},"她说 \"OK\"");
        writer.push({48000,64000},"\xe4\xb8" "X\x80");
        writer.finish_text("auto");
        CHECK(!std::filesystem::exists(emit ? yes : no));
        writer.publish("{}");
    }
    CHECK(read(yes/"transcript.txt")==read(no/"transcript.txt"));
    CHECK(read(yes/"transcript.txt")=="你好她说 \"OK\"�X�\n");
    CHECK(!std::filesystem::exists(no/"segments.jsonl"));
    CHECK(read(yes/"segments.jsonl").find("\"end_sample\":32000,\"text\":\"\"")!=std::string::npos);
    CHECK(read(yes/"reading.md").find("v=abc&foo=bar&t=2s#note")!=std::string::npos);
    CHECK(navigation_link("https://youtu.be/id?x=1&start=2&time_continue=5",60)=="https://youtu.be/id?x=1&t=60s");
}
