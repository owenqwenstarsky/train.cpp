#include "core/util.h"

#include <cctype>
#include <cstdio>

namespace tc::detail {

bool glob_match(const std::string & pattern, const std::string & text) {
    size_t p = 0, t = 0, star = std::string::npos, mark = 0;
    while (t < text.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
            ++p;
            ++t;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            mark = t;
        } else if (star != std::string::npos) {
            p = star + 1;
            t = ++mark;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') {
        ++p;
    }
    return p == pattern.size();
}

std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        const size_t pos = s.find(sep, start);
        out.push_back(s.substr(start, pos - start));
        if (pos == std::string::npos) {
            break;
        }
        start = pos + 1;
    }
    return out;
}

std::string trim(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) {
        ++a;
    }
    while (b > a && std::isspace((unsigned char) s[b - 1])) {
        --b;
    }
    return s.substr(a, b - a);
}

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string format_bytes(uint64_t n) {
    char buf[64];
    if (n >= (1ull << 30)) {
        snprintf(buf, sizeof(buf), "%.2f GiB", n / (double) (1ull << 30));
    } else if (n >= (1ull << 20)) {
        snprintf(buf, sizeof(buf), "%.1f MiB", n / (double) (1ull << 20));
    } else if (n >= (1ull << 10)) {
        snprintf(buf, sizeof(buf), "%.1f KiB", n / 1024.0);
    } else {
        snprintf(buf, sizeof(buf), "%llu B", (unsigned long long) n);
    }
    return buf;
}

uint64_t fnv1a(const void * data, size_t n, uint64_t h) {
    const unsigned char * p = (const unsigned char *) data;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex64(uint64_t v) {
    char buf[17];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
    return buf;
}

}  // namespace tc::detail
