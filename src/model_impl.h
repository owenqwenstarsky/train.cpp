#pragma once

#include "traincpp/model.h"

#include "arch/arch.h"
#include "core/backend.h"
#include "gguf/model_file.h"

#include <memory>

namespace tc::detail {

struct ModelImpl {
    ModelParams                params;
    std::unique_ptr<Backend>   backend;
    std::unique_ptr<ModelFile> file;
    std::unique_ptr<Arch>      arch;
    ModelSummary               summary;
};

}  // namespace tc::detail
