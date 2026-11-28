#include "gguf/model_file.h"

#include "core/log.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tc::detail {

ModelFile::ModelFile(const std::string & path) : path_(path) {
    gguf_init_params params = {};
    params.no_alloc = true;
    params.ctx      = &meta_;
    gguf_ = gguf_init_from_file(path.c_str(), params);
    if (!gguf_) {
        throw Error("failed to read GGUF file '" + path + "'");
    }

    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw Error("failed to open '" + path + "': " + strerror(errno));
    }
    struct stat st;
    if (fstat(fd_, &st) != 0) {
        throw Error("failed to stat '" + path + "': " + strerror(errno));
    }
    size_ = (size_t) st.st_size;
    addr_ = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (addr_ == MAP_FAILED) {
        addr_ = nullptr;
        throw Error("failed to mmap '" + path + "': " + strerror(errno));
    }

    const size_t data_offset = gguf_get_data_offset(gguf_);
    for (ggml_tensor * t = ggml_get_first_tensor(meta_); t; t = ggml_get_next_tensor(meta_, t)) {
        const int64_t tid = gguf_find_tensor(gguf_, ggml_get_name(t));
        const size_t offs = data_offset + gguf_get_tensor_offset(gguf_, tid);
        if (offs + ggml_nbytes(t) > size_) {
            throw Error("tensor '" + std::string(ggml_get_name(t)) + "' extends past the end of '" + path + "' (truncated file?)");
        }
    }
}

ModelFile::~ModelFile() {
    if (buf_) {
        ggml_backend_buffer_free(buf_);
    }
    if (addr_) {
        munmap(addr_, size_);
    }
    if (fd_ >= 0) {
        close(fd_);
    }
    if (meta_) {
        ggml_free(meta_);
    }
    if (gguf_) {
        gguf_free(gguf_);
    }
}

ggml_tensor * ModelFile::find(const std::string & name) const {
    return ggml_get_tensor(meta_, name.c_str());
}

ggml_tensor * ModelFile::require(const std::string & name) const {
    ggml_tensor * t = find(name);
    if (!t) {
        throw Error("tensor '" + name + "' not found in '" + path_ + "'");
    }
    return t;
}

bool ModelFile::has(const std::string & key) const {
    return gguf_find_key(gguf_, key.c_str()) >= 0;
}

std::string ModelFile::get_str(const std::string & key, const std::string & def) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        return def;
    }
    if (gguf_get_kv_type(gguf_, id) != GGUF_TYPE_STRING) {
        throw Error("metadata key '" + key + "' is not a string");
    }
    return gguf_get_val_str(gguf_, id);
}

static int64_t read_int_kv(gguf_context * g, int64_t id, const std::string & key) {
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT8:   return gguf_get_val_u8(g, id);
        case GGUF_TYPE_INT8:    return gguf_get_val_i8(g, id);
        case GGUF_TYPE_UINT16:  return gguf_get_val_u16(g, id);
        case GGUF_TYPE_INT16:   return gguf_get_val_i16(g, id);
        case GGUF_TYPE_UINT32:  return gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:   return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64:  return (int64_t) gguf_get_val_u64(g, id);
        case GGUF_TYPE_INT64:   return gguf_get_val_i64(g, id);
        case GGUF_TYPE_BOOL:    return gguf_get_val_bool(g, id) ? 1 : 0;
        default: throw Error("metadata key '" + key + "' is not an integer");
    }
}

int64_t ModelFile::get_int(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        throw Error("metadata key '" + key + "' not found in '" + path_ + "'");
    }
    return read_int_kv(gguf_, id, key);
}

int64_t ModelFile::get_int(const std::string & key, int64_t def) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    return id < 0 ? def : read_int_kv(gguf_, id, key);
}

double ModelFile::get_float(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        throw Error("metadata key '" + key + "' not found in '" + path_ + "'");
    }
    switch (gguf_get_kv_type(gguf_, id)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(gguf_, id);
        case GGUF_TYPE_FLOAT64: return gguf_get_val_f64(gguf_, id);
        default:                return (double) read_int_kv(gguf_, id, key);
    }
}

double ModelFile::get_float(const std::string & key, double def) const {
    return has(key) ? get_float(key) : def;
}

std::vector<int64_t> ModelFile::get_int_array(const std::string & key) const {
    const int64_t id = gguf_find_key(gguf_, key.c_str());
    if (id < 0) {
        throw Error("metadata key '" + key + "' not found in '" + path_ + "'");
    }
    if (gguf_get_kv_type(gguf_, id) != GGUF_TYPE_ARRAY) {
        return {read_int_kv(gguf_, id, key)};
    }
    const size_t n = gguf_get_arr_n(gguf_, id);
    const void * data = gguf_get_arr_data(gguf_, id);
    std::vector<int64_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        switch (gguf_get_arr_type(gguf_, id)) {
            case GGUF_TYPE_INT32:  out[i] = ((const int32_t  *) data)[i]; break;
            case GGUF_TYPE_UINT32: out[i] = ((const uint32_t *) data)[i]; break;
            case GGUF_TYPE_INT64:  out[i] = ((const int64_t  *) data)[i]; break;
            case GGUF_TYPE_UINT64: out[i] = (int64_t) ((const uint64_t *) data)[i]; break;
            case GGUF_TYPE_INT16:  out[i] = ((const int16_t  *) data)[i]; break;
            case GGUF_TYPE_UINT16: out[i] = ((const uint16_t *) data)[i]; break;
            case GGUF_TYPE_INT8:   out[i] = ((const int8_t   *) data)[i]; break;
            case GGUF_TYPE_UINT8:  out[i] = ((const uint8_t  *) data)[i]; break;
            case GGUF_TYPE_BOOL:   out[i] = ((const int8_t   *) data)[i] ? 1 : 0; break;
            default: throw Error("metadata key '" + key + "' is not an integer array");
        }
    }
    return out;
}

std::vector<bool> ModelFile::get_bool_array(const std::string & key) const {
    std::vector<int64_t> v = get_int_array(key);
    std::vector<bool> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = v[i] != 0;
    }
    return out;
}

size_t ModelFile::tensor_bytes() const {
    size_t n = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(meta_); t; t = ggml_get_next_tensor(meta_, t)) {
        n += ggml_nbytes(t);
    }
    return n;
}

void ModelFile::bind(const Backend & backend) {
    if (buf_) {
        return;
    }
    size_t max_tensor = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(meta_); t; t = ggml_get_next_tensor(meta_, t)) {
        max_tensor = std::max(max_tensor, ggml_nbytes(t));
    }

    if (backend.kind() == BackendKind::CPU) {
        buf_ = ggml_backend_cpu_buffer_from_ptr(addr_, size_);
    } else {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(backend.main_dev(), &props);
        if (!props.caps.buffer_from_host_ptr) {
            throw Error("the backend cannot use memory-mapped weights");
        }
        buf_ = ggml_backend_dev_buffer_from_host_ptr(backend.main_dev(), addr_, size_, max_tensor);
    }
    if (!buf_) {
        throw Error("failed to wrap the weights of '" + path_ + "' in a backend buffer");
    }
    ggml_backend_buffer_set_usage(buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const size_t data_offset = gguf_get_data_offset(gguf_);
    for (ggml_tensor * t = ggml_get_first_tensor(meta_); t; t = ggml_get_next_tensor(meta_, t)) {
        const int64_t tid = gguf_find_tensor(gguf_, ggml_get_name(t));
        char * addr = (char *) addr_ + data_offset + gguf_get_tensor_offset(gguf_, tid);
        if (ggml_backend_tensor_alloc(buf_, t, addr) != GGML_STATUS_SUCCESS) {
            throw Error("failed to bind tensor '" + std::string(ggml_get_name(t)) + "'");
        }
    }
}

}  // namespace tc::detail
