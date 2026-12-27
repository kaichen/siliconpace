#pragma once
#include <filesystem>
#include <string>

namespace ming {
int prepare(int argc, char **argv);
std::filesystem::path weightFile(const std::filesystem::path &directory,
                                 const std::filesystem::path &cache,
                                 const std::string &precision);
}
