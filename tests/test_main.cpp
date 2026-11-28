#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"

#include "traincpp/common.h"

#include <cstdlib>

int main(int argc, char ** argv) {
    tc::set_log_level(getenv("TRAINCPP_TEST_VERBOSE") ? tc::LogLevel::Debug : tc::LogLevel::Warn);
    tc::install_log_handlers();
    doctest::Context ctx;
    ctx.applyCommandLine(argc, argv);
    return ctx.run();
}
