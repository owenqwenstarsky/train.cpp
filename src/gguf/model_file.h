#pragma once

#include "core/backend.h"

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tc::detail {

// GGUF file opened with mmap; tensor metadata lives in a no_alloc ggml context
class ModelFile {
  public:
    explicit ModelFile(const std::string & path);
    ~ModelFile();
    ModelFile(const ModelFile &) = delete;
    ModelFile & operator=(const ModelFile &) = delete;

    const std::string & path() const { return path_; }
    gguf_context *       gguf() const { return gguf_; }
    ggml_context *       meta() const { return meta_; }

    ggml_tensor * find(const std::string & name) const;
    ggml_tensor * require(const std::string & name) const;  // throws when missing

    // metadata
    bool        has(const std::string & key) const;
    std::string get_str(const std::string & key, const std::string & def = "") const;
    int64_t     get_int(const std::string & key) const;  // throws when missing
    int64_t     get_int(const std::string & key, int64_t def) const;
    double      get_float(const std::string & key) const;
    double      get_float(const std::string & key, double def) const;
    std::vector<int64_t> get_int_array(const std::string & key) const;
    std::vector<bool>    get_bool_array(const std::string & key) const;

    // makes the tensor data available to the backend without copying (zero-copy wrap of the mapping)
    void bind(const Backend & backend);
    bool bound() const { return buf_ != nullptr; }

    size_t file_size() const { return size_; }
    size_t tensor_bytes() const;

  private:
    std::string           path_;
    gguf_context *        gguf_ = nullptr;
    ggml_context *        meta_ = nullptr;
    void *                addr_ = nullptr;
    size_t                size_ = 0;
    int                   fd_   = -1;
    ggml_backend_buffer_t buf_  = nullptr;
};

}  // namespace tc::detail
