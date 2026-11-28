#include "core/log.h"

#include "ggml.h"
#include "llama.h"

#include <atomic>
#include <cstdio>

namespace tc {

static std::atomic<int> g_log_level{(int) LogLevel::Info};

void set_log_level(LogLevel level) {
    g_log_level = (int) level;
}

LogLevel get_log_level() {
    return (LogLevel) g_log_level.load();
}

static void ggml_log_handler(ggml_log_level level, const char * text, void *) {
    LogLevel l = LogLevel::Debug;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: l = LogLevel::Error; break;
        case GGML_LOG_LEVEL_WARN:  l = LogLevel::Warn;  break;
        // ggml and llama.cpp are verbose at the info level, treat it as debug
        default:                   l = LogLevel::Debug; break;
    }
    if ((int) l >= g_log_level.load()) {
        fputs(text, stderr);
    }
}

void install_log_handlers() {
    ggml_log_set(ggml_log_handler, nullptr);
    llama_log_set(ggml_log_handler, nullptr);
}

namespace detail {

void log(LogLevel level, const char * fmt, ...) {
    if ((int) level < g_log_level.load()) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fputc('\n', stderr);
}

}  // namespace detail
}  // namespace tc
