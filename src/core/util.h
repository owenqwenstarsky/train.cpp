#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace tc::detail {

// shell-style glob with '*' and '?'
bool glob_match(const std::string & pattern, const std::string & text);

std::vector<std::string> split(const std::string & s, char sep);
std::string trim(const std::string & s);
bool starts_with(const std::string & s, const std::string & prefix);
bool ends_with(const std::string & s, const std::string & suffix);

std::string format_bytes(uint64_t n);

// 64-bit FNV-1a, used for cache keys
uint64_t fnv1a(const void * data, size_t n, uint64_t h = 1469598103934665603ull);
std::string hex64(uint64_t v);

class Timer {
  public:
    Timer() : t0_(std::chrono::steady_clock::now()) {}
    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    }
  private:
    std::chrono::steady_clock::time_point t0_;
};

}  // namespace tc::detail
