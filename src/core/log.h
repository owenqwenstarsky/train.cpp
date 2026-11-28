#pragma once

#include "traincpp/common.h"

#include <cstdarg>

namespace tc::detail {

void log(LogLevel level, const char * fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

}  // namespace tc::detail

#define TC_LOG_DEBUG(...) ::tc::detail::log(::tc::LogLevel::Debug, __VA_ARGS__)
#define TC_LOG_INFO(...)  ::tc::detail::log(::tc::LogLevel::Info, __VA_ARGS__)
#define TC_LOG_WARN(...)  ::tc::detail::log(::tc::LogLevel::Warn, __VA_ARGS__)
#define TC_LOG_ERROR(...) ::tc::detail::log(::tc::LogLevel::Error, __VA_ARGS__)
