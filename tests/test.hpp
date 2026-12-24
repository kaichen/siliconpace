#pragma once
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

#define CHECK(expr) do {if (!(expr)) throw std::runtime_error(\
    std::string(__FILE__)+":"+std::to_string(__LINE__)+": " #expr);} while (false)

inline void near(float a,float b,float tolerance) {
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a-b)>tolerance)
        throw std::runtime_error("got "+std::to_string(a)+", expected "+std::to_string(b)+
                                 ", tolerance "+std::to_string(tolerance));
}
struct Temp {
    std::filesystem::path dir;
    Temp() {
        std::string pattern=(std::filesystem::temp_directory_path()/"pacetranscribe-test.XXXXXX").string();
        if (!mkdtemp(pattern.data())) throw std::runtime_error("mkdtemp");
        dir=pattern;
    }
    ~Temp() {std::error_code ec;std::filesystem::remove_all(dir,ec);}
};
inline const std::filesystem::path root=FLASH_ROOT;
