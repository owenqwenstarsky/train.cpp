// make-tiny-model: writes a small random Qwen3.5 dense GGUF for tests and experiments

#include "tiny_model.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char ** argv) {
    tc::tiny::TinyModelOptions o;
    std::string out;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--out") {
            out = next();
        } else if (a == "--layers") {
            o.n_layer = std::stoi(next());
        } else if (a == "--seed") {
            o.seed = std::stoull(next());
        } else if (a == "--type") {
            const std::string t = next();
            bool found = false;
            for (int k = 0; k < GGML_TYPE_COUNT; ++k) {
                const char * n = ggml_type_name((ggml_type) k);
                if (n && t == n) {
                    o.weight_type = o.embd_type = (ggml_type) k;
                    found = true;
                }
            }
            if (!found) {
                fprintf(stderr, "unknown type %s\n", t.c_str());
                return 1;
            }
        } else if (a == "--fused") {
            o.fused_attn_qkv = o.fused_ssm = true;
        } else if (a == "--untied") {
            o.tied_output = false;
        } else if (a == "--mtp") {
            o.mtp = true;
        } else if (a == "--chat-template") {
            const std::string path = next();
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                fprintf(stderr, "cannot read %s\n", path.c_str());
                return 1;
            }
            std::stringstream ss;
            ss << in.rdbuf();
            o.chat_template = ss.str();
        } else {
            fprintf(stderr,
                    "usage: make-tiny-model --out PATH [--layers N] [--seed N] [--type f32|f16|q8_0|q4_K|...] [--fused] "
                    "[--untied] [--mtp] [--chat-template JINJA_FILE]\n");
            return a == "-h" || a == "--help" ? 0 : 1;
        }
    }
    if (out.empty()) {
        fprintf(stderr, "--out is required\n");
        return 1;
    }
    try {
        const int n_vocab = tc::tiny::write_tiny_model(out, o);
        printf("wrote %s (%d layers, vocab %d)\n", out.c_str(), o.n_layer, n_vocab);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
