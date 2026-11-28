#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace tc {

// all library errors are reported with this exception type
class Error : public std::runtime_error {
  public:
    explicit Error(const std::string & msg) : std::runtime_error(msg) {}
};

enum class BackendKind {
    CPU,
    Metal,
};

const char * backend_kind_name(BackendKind kind);
BackendKind  parse_backend_kind(const std::string & s);  // "cpu" | "metal"
BackendKind  default_backend_kind();                     // Metal when built with it, else CPU

enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3, None = 4 };

void     set_log_level(LogLevel level);
LogLevel get_log_level();

// also silences or forwards the ggml / llama.cpp logs according to the level
void install_log_handlers();

}  // namespace tc
