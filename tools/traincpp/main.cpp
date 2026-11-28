// traincpp command line: info, audit, train, eval, render

#include "traincpp/traincpp.h"

#include <nlohmann/json.hpp>

#include <sys/resource.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

std::atomic<bool> g_stop{false};

void on_sigint(int) {
    if (g_stop.exchange(true)) {
        std::_Exit(130);
    }
}

struct Flag {
    const char * name;
    const char * arg;   // nullptr for boolean flags
    const char * help;
};

// every option, shared by the commands that use it
const Flag k_flags[] = {
    {"model", "PATH", "base model GGUF"},
    {"backend", "NAME", "metal | cpu (default: metal when available)"},
    {"threads", "N", "CPU threads (default: performance cores)"},
    {"config", "PATH", "JSON file with option values (command line options take precedence)"},
    {"data", "PATH", "training (or evaluation) data, JSONL"},
    {"eval", "PATH", "evaluation data for train, JSONL"},
    {"format", "NAME", "auto | text | prompt-completion | chat (default auto)"},
    {"chat-context", "NAME", "exact | single: how conversations become samples (default exact)"},
    {"out", "PATH", "output adapter GGUF"},
    {"adapter", "PATH", "adapter GGUF to evaluate"},
    {"rank", "N", "LoRA rank (default 16)"},
    {"alpha", "X", "LoRA alpha (default 32)"},
    {"targets", "LIST", "comma separated target patterns (default all)"},
    {"exclude", "LIST", "comma separated patterns removed from the targets"},
    {"seq-len", "N", "maximum tokens per sequence (default 2048)"},
    {"micro-batch", "N", "sequences per micro-batch (default 1)"},
    {"grad-accum", "N", "micro-batches per optimizer step (default 1)"},
    {"lr", "X", "peak learning rate (default 2e-4)"},
    {"schedule", "NAME", "cosine | linear | constant (default cosine)"},
    {"min-lr-ratio", "X", "final lr / peak lr for cosine and linear (default 0)"},
    {"warmup", "N", "warmup steps (default 0)"},
    {"steps", "N", "optimizer steps (default 1000)"},
    {"weight-decay", "X", "AdamW weight decay (default 0)"},
    {"grad-clip", "X", "global gradient norm clip, 0 disables (default 1)"},
    {"head-chunk", "N", "tokens per LM head chunk (default 256)"},
    {"chunk-len", "N", "tokens per chunk of longer sequences, which are processed chunk by chunk with exact gradients; "
                       "auto = the largest chunk whose memory estimate fits the device, 0 = whole sequences (default auto)"},
    {"seed", "N", "seed for the LoRA init and the data order (default 42)"},
    {"no-shuffle", nullptr, "keep the data order"},
    {"drop-long", nullptr, "drop sequences longer than seq-len instead of truncating them"},
    {"eval-every", "N", "evaluate every N steps (default 0 = only at the end)"},
    {"save-every", "N", "checkpoint every N steps (default 0 = off)"},
    {"checkpoint-dir", "PATH", "directory for checkpoints"},
    {"resume", "PATH", "checkpoint directory to resume from"},
    {"metrics", "PATH", "metrics JSONL (default: the output path with .metrics.jsonl in place of .gguf)"},
    {"cache-dir", "PATH", "tokenized dataset cache (default .cache/traincpp, 'none' disables)"},
    {"adapter-dtype", "NAME", "f32 | f16 (default f32)"},
    {"log-every", "N", "print every N steps (default 1)"},
    {"line", "N", "render: first line of the data file to show (default 1)"},
    {"count", "N", "render: number of lines to show (default 1)"},
    {"verbose", nullptr, "debug logging"},
    {"quiet", nullptr, "warnings and errors only"},
};

const Flag * find_flag(const std::string & name) {
    for (const auto & f : k_flags) {
        if (name == f.name) {
            return &f;
        }
    }
    return nullptr;
}

class Options {
  public:
    Options(int argc, char ** argv, int first) {
        for (int i = first; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                help = true;
                continue;
            }
            if (a.rfind("--", 0) != 0) {
                throw tc::Error("unexpected argument '" + a + "'");
            }
            a = a.substr(2);
            std::string value;
            bool has_value = false;
            if (const auto eq = a.find('='); eq != std::string::npos) {
                value = a.substr(eq + 1);
                a = a.substr(0, eq);
                has_value = true;
            }
            const Flag * f = find_flag(a);
            if (!f) {
                throw tc::Error("unknown option '--" + a + "'");
            }
            if (f->arg) {
                if (!has_value) {
                    if (i + 1 >= argc) {
                        throw tc::Error("option '--" + a + "' needs a value");
                    }
                    value = argv[++i];
                }
            } else {
                value = has_value ? value : "true";
            }
            cli_[a] = value;
        }
        if (cli_.count("config")) {
            load_config(cli_["config"]);
        }
    }

    bool help = false;

    bool has(const std::string & k) const { return cli_.count(k) || cfg_.count(k); }

    std::string str(const std::string & k, const std::string & def = "") const {
        if (auto it = cli_.find(k); it != cli_.end()) {
            return it->second;
        }
        if (auto it = cfg_.find(k); it != cfg_.end()) {
            return it->second;
        }
        return def;
    }

    std::string req(const std::string & k) const {
        if (!has(k)) {
            throw tc::Error("missing required option --" + k);
        }
        return str(k);
    }

    int64_t integer(const std::string & k, int64_t def) const {
        if (!has(k)) {
            return def;
        }
        try {
            size_t pos = 0;
            const std::string s = str(k);
            const long long v = std::stoll(s, &pos);
            if (pos != s.size()) {
                throw std::invalid_argument(s);
            }
            return v;
        } catch (const std::exception &) {
            throw tc::Error("option --" + k + " expects an integer, got '" + str(k) + "'");
        }
    }

    double number(const std::string & k, double def) const {
        if (!has(k)) {
            return def;
        }
        try {
            size_t pos = 0;
            const std::string s = str(k);
            const double v = std::stod(s, &pos);
            if (pos != s.size()) {
                throw std::invalid_argument(s);
            }
            return v;
        } catch (const std::exception &) {
            throw tc::Error("option --" + k + " expects a number, got '" + str(k) + "'");
        }
    }

    bool flag(const std::string & k) const {
        const std::string v = str(k, "false");
        return v == "true" || v == "1" || v == "yes";
    }

    // every option that was given, for the checkpoint
    json to_json() const {
        json j = json::object();
        for (const auto & [k, v] : cfg_) j[k] = v;
        for (const auto & [k, v] : cli_) j[k] = v;
        j.erase("config");
        j.erase("resume");
        return j;
    }

  private:
    void load_config(const std::string & path) {
        std::ifstream in(path);
        if (!in) {
            throw tc::Error("cannot open config '" + path + "'");
        }
        json j;
        try {
            in >> j;
        } catch (const std::exception & e) {
            throw tc::Error("invalid JSON in config '" + path + "': " + e.what());
        }
        if (!j.is_object()) {
            throw tc::Error("config '" + path + "' must be a JSON object");
        }
        for (auto it = j.begin(); it != j.end(); ++it) {
            std::string k = it.key();
            for (auto & c : k) c = c == '_' ? '-' : c;
            if (!find_flag(k) || k == "config") {
                throw tc::Error("unknown key '" + it.key() + "' in config '" + path + "'");
            }
            const json & v = it.value();
            if (v.is_string()) {
                cfg_[k] = v.get<std::string>();
            } else if (v.is_boolean()) {
                cfg_[k] = v.get<bool>() ? "true" : "false";
            } else if (v.is_array()) {
                std::string s;
                for (const auto & e : v) {
                    s += (s.empty() ? "" : ",") + (e.is_string() ? e.get<std::string>() : e.dump());
                }
                cfg_[k] = s;
            } else {
                cfg_[k] = v.dump();
            }
        }
    }

    std::map<std::string, std::string> cli_;
    std::map<std::string, std::string> cfg_;
};

std::vector<std::string> split_list(const std::string & s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const auto b = item.find_first_not_of(" \t");
        const auto e = item.find_last_not_of(" \t");
        if (b != std::string::npos) {
            out.push_back(item.substr(b, e - b + 1));
        }
    }
    return out;
}

std::string fmt_bytes(double b) {
    const char * units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    int u = 0;
    while (b >= 1024.0 && u < 4) {
        b /= 1024.0;
        ++u;
    }
    char buf[32];
    snprintf(buf, sizeof(buf), u == 0 ? "%.0f %s" : "%.2f %s", b, units[u]);
    return buf;
}

size_t peak_rss() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
    return (size_t) ru.ru_maxrss;
#else
    return (size_t) ru.ru_maxrss * 1024;
#endif
}

void setup_logging(const Options & o) {
    tc::set_log_level(o.flag("verbose") ? tc::LogLevel::Debug : o.flag("quiet") ? tc::LogLevel::Warn : tc::LogLevel::Info);
    tc::install_log_handlers();
}

std::unique_ptr<tc::BaseModel> load_model(const Options & o) {
    tc::ModelParams mp;
    mp.path = o.req("model");
    if (o.has("backend")) {
        mp.backend = tc::parse_backend_kind(o.str("backend"));
    }
    mp.n_threads = (int) o.integer("threads", 0);
    return tc::BaseModel::load(mp);
}

tc::LoraConfig lora_config(const Options & o) {
    tc::LoraConfig c;
    c.rank  = (int) o.integer("rank", 16);
    c.alpha = (float) o.number("alpha", 32.0);
    if (o.has("targets")) {
        c.targets = split_list(o.str("targets"));
    }
    if (o.has("exclude")) {
        c.exclude = split_list(o.str("exclude"));
    }
    c.seed = (uint64_t) o.integer("seed", 42);
    if (c.rank <= 0) {
        throw tc::Error("--rank must be positive");
    }
    return c;
}

tc::DatasetOptions dataset_options(const Options & o) {
    tc::DatasetOptions d;
    d.format     = tc::parse_data_format(o.str("format", "auto"));
    d.max_tokens = o.integer("seq-len", 2048) + 1;  // seq-len inputs plus the last target
    d.drop_long  = o.flag("drop-long");
    d.chat_context = tc::parse_chat_context(o.str("chat-context", "exact"));
    d.n_threads  = (int) o.integer("threads", 0);
    const std::string cache = o.str("cache-dir", ".cache/traincpp");
    d.cache_dir  = cache == "none" ? "" : cache;
    return d;
}

std::vector<tc::Sample> load_data(const std::string & path, const tc::Tokenizer & tok, const tc::DatasetOptions & d) {
    tc::DatasetStats st;
    auto samples = tc::load_jsonl_dataset(path, tok, d, &st);
    printf("data %s: %lld samples, %lld tokens, %lld targets, %lld dropped, %lld truncated%s\n", path.c_str(),
           (long long) st.n_samples, (long long) st.n_tokens, (long long) st.n_targets, (long long) st.n_dropped,
           (long long) st.n_truncated, st.from_cache ? " (cached)" : "");
    return samples;
}

std::vector<tc::Batch> sequential_batches(const std::vector<tc::Sample> & samples, int64_t micro_batch, int64_t seq_len,
                                          int32_t pad) {
    std::vector<tc::Batch> out;
    for (size_t i = 0; i < samples.size(); i += (size_t) micro_batch) {
        std::vector<const tc::Sample *> ss;
        for (size_t j = i; j < std::min(samples.size(), i + (size_t) micro_batch); ++j) {
            ss.push_back(&samples[j]);
        }
        out.push_back(tc::Batcher::make_batch(ss, seq_len, pad));
    }
    return out;
}

int32_t pad_token(const tc::Tokenizer & tok) {
    return tok.eos() >= 0 ? tok.eos() : 0;
}

// memory the automatic chunk length plans for: Metal's recommended working set already leaves room for the system,
// the physical memory of a CPU run does not
size_t memory_budget(const tc::BaseModel & model) {
    const double share = model.backend() == tc::BackendKind::Metal ? 0.9 : 0.75;
    return (size_t) ((double) tc::device_memory(model) * share);
}

// --chunk-len: tokens per chunk, 0 for whole sequences
int64_t chunk_len(const Options & o, const tc::BaseModel & model, const tc::LoraConfig & lcfg, int64_t micro, int64_t seq_len,
                  int64_t head_chunk) {
    if (o.str("chunk-len", "auto") != "auto") {
        const int64_t n = o.integer("chunk-len", 0);
        if (n < 0) {
            throw tc::Error("--chunk-len must be auto, 0 or positive");
        }
        return n < seq_len ? n : 0;
    }
    const size_t budget = memory_budget(model);
    const int64_t c = tc::choose_chunk_len(model, lcfg, micro, seq_len, head_chunk, budget);
    const auto e = tc::estimate_memory(model, lcfg, micro, seq_len, head_chunk, c);
    if (e.total() > budget) {
        fprintf(stderr,
                "warning: the estimated peak memory (%s) exceeds the memory budget (%s) even with chunks of %lld tokens; "
                "lower --seq-len, --micro-batch or --head-chunk, or restrict --targets\n",
                fmt_bytes((double) e.total()).c_str(), fmt_bytes((double) budget).c_str(), (long long) c);
    }
    return c < seq_len ? c : 0;
}

void print_chunking(int64_t chunk, int64_t seq_len) {
    if (chunk > 0) {
        printf("sequences longer than %lld tokens are processed in chunks of %lld tokens (up to %lld chunks)\n",
               (long long) chunk, (long long) chunk, (long long) ((seq_len + chunk - 1) / chunk));
    }
}

void warn_context(const tc::BaseModel & model, int64_t seq_len) {
    const int64_t n_ctx = model.summary().n_ctx_train;
    if (n_ctx > 0 && seq_len > n_ctx) {
        fprintf(stderr, "warning: --seq-len %lld is longer than the context the model was trained on (%lld tokens)\n",
                (long long) seq_len, (long long) n_ctx);
    }
}

void print_usage() {
    printf("usage: traincpp <command> [options]\n\n"
           "commands:\n"
           "  info   --model M [--targets ...] [--rank R] [--seq-len N] [--micro-batch B] [--chunk-len N]\n"
           "  audit  --model M [--backend metal|cpu] [--targets ...] [--seq-len N] [--micro-batch B]\n"
           "  train  --model M --data D --out A [options]\n"
           "  eval   --model M --data D [--adapter A]\n"
           "  render --model M --data D [--line N] [--count K]   show samples with their target tokens marked\n\n"
           "options:\n");
    for (const auto & f : k_flags) {
        std::string s = std::string("--") + f.name + (f.arg ? std::string(" ") + f.arg : "");
        printf("  %-24s %s\n", s.c_str(), f.help);
    }
}

//
// info
//

int cmd_info(const Options & o) {
    auto model = load_model(o);
    const auto & s = model->summary();
    printf("model:        %s\n", model->path().c_str());
    printf("arch:         %s%s\n", s.arch.c_str(), s.name.empty() ? "" : (" (" + s.name + ")").c_str());
    printf("backend:      %s\n", tc::backend_kind_name(model->backend()));
    printf("layers:       %lld  %s\n", (long long) s.n_layer, s.layer_pattern.c_str());
    printf("n_embd:       %lld\n", (long long) s.n_embd);
    printf("n_ff:         %lld\n", (long long) s.n_ff);
    printf("n_vocab:      %lld\n", (long long) s.n_vocab);
    printf("n_ctx_train:  %lld\n", (long long) s.n_ctx_train);
    printf("tied output:  %s\n", s.tied_output ? "yes" : "no");
    printf("weights:      %s\n", fmt_bytes((double) s.weights_bytes).c_str());

    std::map<std::string, std::pair<int, size_t>> types;
    for (const auto & t : model->tensors()) {
        auto & e = types[t.type];
        e.first++;
        e.second += t.nbytes;
    }
    printf("tensor types:");
    for (const auto & [t, e] : types) {
        printf("  %s x%d (%s)", t.c_str(), e.first, fmt_bytes((double) e.second).c_str());
    }
    printf("\n");

    const auto cfg = lora_config(o);
    const auto targets = tc::resolve_lora_targets(*model, cfg);
    std::map<std::string, int> short_names;
    for (const auto & n : targets) {
        std::string sn = n;
        if (sn.rfind("blk.", 0) == 0) {
            sn = sn.substr(sn.find('.', 4) + 1);
        }
        short_names[sn]++;
    }
    printf("lora targets: %zu of %zu targetable weights\n", targets.size(), model->lora_targetable().size());
    for (const auto & [n, c] : short_names) {
        printf("  %-28s x%d\n", n.c_str(), c);
    }

    const int64_t mb    = o.integer("micro-batch", 1);
    const int64_t seq   = o.integer("seq-len", 2048);
    const int64_t hc    = o.integer("head-chunk", 256);
    warn_context(*model, seq);
    const int64_t chunk = chunk_len(o, *model, cfg, mb, seq, hc);
    const auto e = tc::estimate_memory(*model, cfg, mb, seq, hc, chunk);
    printf("memory estimate (rank %d, micro-batch %lld, seq-len %lld, %s):\n", cfg.rank, (long long) mb, (long long) seq,
           chunk > 0 ? ("chunks of " + std::to_string(chunk) + " tokens").c_str() : "whole sequences");
    printf("  weights      %s\n", fmt_bytes((double) e.weights).c_str());
    printf("  lora+adamw   %s\n", fmt_bytes((double) e.lora).c_str());
    printf("  checkpoints  %s\n", fmt_bytes((double) e.checkpoints).c_str());
    printf("  layer work   %s\n", fmt_bytes((double) e.layer_work).c_str());
    printf("  head work    %s\n", fmt_bytes((double) e.head_work).c_str());
    if (chunk > 0) {
        printf("  carried      %s\n", fmt_bytes((double) e.carried).c_str());
    }
    printf("  total        %s\n", fmt_bytes((double) e.total()).c_str());
    printf("  budget       %s (%s device memory)\n", fmt_bytes((double) memory_budget(*model)).c_str(),
           tc::backend_kind_name(model->backend()));
    return 0;
}

//
// audit
//

int cmd_audit(const Options & o) {
    auto model = load_model(o);
    auto adapter = tc::LoraAdapter::create(*model, lora_config(o));
    const int64_t mb  = o.integer("micro-batch", 1);
    const int64_t seq = o.integer("seq-len", 256);
    const auto r = tc::audit_training_graph(*model, *adapter, mb, seq);
    printf("backend %s: %lld nodes in the training graphs, %zu unsupported op kinds\n",
           tc::backend_kind_name(model->backend()), (long long) r.n_nodes, r.unsupported.size());
    for (const auto & u : r.unsupported) {
        printf("  unsupported: %s\n", u.c_str());
    }
    return r.unsupported.empty() ? 0 : 2;
}

//
// eval
//

int cmd_eval(const Options & o) {
    auto model = load_model(o);
    auto tok = tc::Tokenizer::load(model->path());
    const auto samples = load_data(o.req("data"), *tok, dataset_options(o));

    std::unique_ptr<tc::LoraAdapter> adapter;
    if (o.has("adapter")) {
        adapter = tc::LoraAdapter::load_gguf(*model, o.str("adapter"));
    } else {
        // an untrained adapter (B = 0) leaves the base model unchanged
        tc::LoraConfig c;
        c.rank = 1;
        c.targets = {"blk.0.ffn_down.weight"};
        adapter = tc::LoraAdapter::create(*model, c);
    }
    const int64_t micro   = o.integer("micro-batch", 1);
    const int64_t seq_len = o.integer("seq-len", 2048);
    if (micro <= 0 || seq_len <= 0) {
        throw tc::Error("--seq-len and --micro-batch must be positive");
    }
    warn_context(*model, seq_len);
    tc::TrainConfig tcfg;
    tcfg.head_chunk = o.integer("head-chunk", 256);
    tcfg.chunk_len  = chunk_len(o, *model, adapter->config(), micro, seq_len, tcfg.head_chunk);
    print_chunking(tcfg.chunk_len, seq_len);
    tc::Trainer trainer(*model, *adapter, tcfg);
    const auto batches = sequential_batches(samples, micro, seq_len, pad_token(*tok));
    const auto em = trainer.evaluate(batches);
    printf("eval loss %.6f  ppl %.4f  (%lld target tokens)\n", em.loss, std::exp(em.loss), (long long) em.n_targets);
    return 0;
}

//
// train
//

void save_checkpoint(const fs::path & dir, const tc::Trainer & trainer, const tc::LoraAdapter & adapter,
                     const tc::Batcher & batcher, const Options & o) {
    fs::create_directories(dir);
    json extra;
    extra["epoch"]   = batcher.epoch();
    extra["cursor"]  = batcher.position();
    extra["options"] = o.to_json();
    trainer.save_state((dir / "state.gguf").string(), extra.dump());
    adapter.save_gguf((dir / "adapter.gguf").string());
}

int cmd_train(const Options & o) {
    const std::string out = o.req("out");
    auto model = load_model(o);
    auto tok = tc::Tokenizer::load(model->path());
    const auto dopts = dataset_options(o);
    const auto train = load_data(o.req("data"), *tok, dopts);
    std::vector<tc::Sample> eval;
    if (o.has("eval")) {
        eval = load_data(o.str("eval"), *tok, dopts);
    }

    const auto lcfg = lora_config(o);
    auto adapter = tc::LoraAdapter::create(*model, lcfg);

    tc::TrainConfig tcfg;
    tcfg.max_steps    = o.integer("steps", 1000);
    tcfg.lr           = o.number("lr", 2e-4);
    tcfg.schedule     = tc::parse_lr_schedule(o.str("schedule", "cosine"));
    tcfg.min_lr_ratio = o.number("min-lr-ratio", 0.0);
    tcfg.warmup_steps = o.integer("warmup", 0);
    tcfg.weight_decay = o.number("weight-decay", 0.0);
    tcfg.grad_clip    = o.number("grad-clip", 1.0);
    tcfg.head_chunk   = o.integer("head-chunk", 256);

    const int64_t seq_len    = o.integer("seq-len", 2048);
    const int64_t micro      = o.integer("micro-batch", 1);
    const int64_t accum      = o.integer("grad-accum", 1);
    const int64_t save_every = o.integer("save-every", 0);
    const int64_t eval_every = o.integer("eval-every", 0);
    const int64_t log_every  = std::max<int64_t>(1, o.integer("log-every", 1));
    if (accum <= 0 || micro <= 0 || seq_len <= 0) {
        throw tc::Error("--seq-len, --micro-batch and --grad-accum must be positive");
    }
    warn_context(*model, seq_len);
    tcfg.chunk_len = chunk_len(o, *model, lcfg, micro, seq_len, tcfg.head_chunk);
    tc::Trainer trainer(*model, *adapter, tcfg);
    const fs::path ckpt_dir = o.str("checkpoint-dir", "");
    if (save_every > 0 && ckpt_dir.empty()) {
        throw tc::Error("--save-every needs --checkpoint-dir");
    }

    tc::Batcher batcher(train, micro, seq_len, lcfg.seed, !o.flag("no-shuffle"), pad_token(*tok));

    if (o.has("resume")) {
        const fs::path dir = o.str("resume");
        const json extra = json::parse(trainer.load_state((dir / "state.gguf").string()));
        batcher.set_state(extra.value("epoch", (int64_t) 0), extra.value("cursor", (int64_t) 0));
        printf("resumed from %s at step %lld\n", dir.c_str(), (long long) trainer.step_count());
    }

    const std::string metrics_path = o.str("metrics", fs::path(out).replace_extension("").string() + ".metrics.jsonl");
    std::ofstream metrics(metrics_path, o.has("resume") ? std::ios::app : std::ios::trunc);
    if (!metrics) {
        throw tc::Error("cannot open metrics file '" + metrics_path + "'");
    }

    const auto mem = tc::estimate_memory(*model, lcfg, micro, seq_len, tcfg.head_chunk, tcfg.chunk_len);
    printf("training %lld LoRA parameters on %zu targets, rank %d, alpha %g; steps %lld, %lld x %lld sequences per step\n",
           (long long) adapter->n_params(), adapter->targets().size(), lcfg.rank, (double) lcfg.alpha,
           (long long) tcfg.max_steps, (long long) micro, (long long) accum);
    print_chunking(tcfg.chunk_len, seq_len);
    printf("estimated peak memory %s\n", fmt_bytes((double) mem.total()).c_str());

    std::vector<tc::Batch> eval_batches;
    if (!eval.empty()) {
        eval_batches = sequential_batches(eval, micro, seq_len, pad_token(*tok));
    }
    auto run_eval = [&](int64_t step) {
        if (eval_batches.empty()) {
            return;
        }
        const auto em = trainer.evaluate(eval_batches);
        printf("step %lld  eval loss %.4f  ppl %.3f\n", (long long) step, em.loss, std::exp(em.loss));
        json j = {{"step", step}, {"eval_loss", em.loss}, {"eval_targets", em.n_targets}};
        metrics << j.dump() << "\n";
        metrics.flush();
    };

    std::signal(SIGINT, on_sigint);
    while (trainer.step_count() < tcfg.max_steps && !g_stop) {
        std::vector<tc::Batch> mbs;
        for (int64_t i = 0; i < accum; ++i) {
            mbs.push_back(batcher.next());
        }
        int64_t n_targets = 0;
        for (const auto & b : mbs) n_targets += b.n_label_tokens();
        if (n_targets == 0) {
            continue;
        }
        const auto sm = trainer.step(mbs);
        const double tps = sm.seconds > 0 ? (double) sm.n_tokens / sm.seconds : 0.0;
        if (sm.step % log_every == 0 || sm.step == tcfg.max_steps) {
            printf("step %lld/%lld  loss %.4f  lr %.3e  gnorm %.3f  %.0f tok/s  epoch %lld\n", (long long) sm.step,
                   (long long) tcfg.max_steps, sm.loss, sm.lr, sm.grad_norm, tps, (long long) batcher.epoch());
            fflush(stdout);
        }
        json j = {{"step", sm.step},           {"loss", sm.loss},         {"lr", sm.lr},
                  {"grad_norm", sm.grad_norm}, {"tokens", sm.n_tokens},   {"targets", sm.n_targets},
                  {"seconds", sm.seconds},     {"tokens_per_s", tps},     {"epoch", batcher.epoch()},
                  {"peak_rss", peak_rss()}};
        metrics << j.dump() << "\n";
        metrics.flush();

        if (eval_every > 0 && sm.step % eval_every == 0) {
            run_eval(sm.step);
        }
        if (save_every > 0 && sm.step % save_every == 0) {
            const fs::path d = ckpt_dir / ("step-" + std::to_string(sm.step));
            save_checkpoint(d, trainer, *adapter, batcher, o);
            printf("saved checkpoint %s\n", d.c_str());
        }
    }
    if (g_stop) {
        printf("interrupted at step %lld\n", (long long) trainer.step_count());
        if (!ckpt_dir.empty()) {
            const fs::path d = ckpt_dir / ("step-" + std::to_string(trainer.step_count()));
            save_checkpoint(d, trainer, *adapter, batcher, o);
            printf("saved checkpoint %s\n", d.c_str());
        }
    } else if (eval_every == 0 || trainer.step_count() % eval_every != 0) {
        run_eval(trainer.step_count());
    }

    const std::string dt = o.str("adapter-dtype", "f32");
    if (dt != "f32" && dt != "f16") {
        throw tc::Error("--adapter-dtype must be f32 or f16");
    }
    adapter->save_gguf(out, dt == "f16" ? tc::AdapterDType::F16 : tc::AdapterDType::F32);
    printf("wrote adapter %s (peak RSS %s)\n", out.c_str(), fmt_bytes((double) peak_rss()).c_str());
    return 0;
}

//
// render
//

int cmd_render(const Options & o) {
    const std::string path = o.req("data");
    auto tok = tc::Tokenizer::load(o.req("model"));
    const auto d = dataset_options(o);
    const int64_t first = o.integer("line", 1);
    const int64_t count = o.integer("count", 1);
    if (first < 1 || count < 1) {
        throw tc::Error("--line and --count must be positive");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw tc::Error("cannot open dataset '" + path + "'");
    }
    // targets are shown in green on a terminal, between ⟦ and ⟧ otherwise
    const bool color = isatty(fileno(stdout));
    const char * mark_open  = color ? "\x1b[32m" : "\xe2\x9f\xa6";
    const char * mark_close = color ? "\x1b[0m" : "\xe2\x9f\xa7";

    tc::DataFormat fmt = d.format;
    std::string line;
    int64_t line_no = 0, shown = 0;
    while (shown < count && std::getline(in, line)) {
        ++line_no;
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        if (fmt == tc::DataFormat::Auto) {
            fmt = tc::detect_line_format(line);  // from the first line, as in training
        }
        if (line_no < first) {
            continue;
        }
        ++shown;
        std::vector<tc::Sample> samples;
        try {
            samples = tc::make_line_samples(line, fmt, *tok, d, line_no);
        } catch (const tc::Error & e) {
            throw tc::Error(path + ": " + e.what());
        }
        if (samples.empty()) {
            printf("== line %lld: no trained assistant turn, skipped in training\n\n", (long long) line_no);
            continue;
        }
        for (size_t k = 0; k < samples.size(); ++k) {
            const auto & s = samples[k];
            int64_t n_targets = 0;
            for (size_t i = 1; i < s.mask.size(); ++i) {
                n_targets += s.mask[i] != 0;
            }
            std::string note;
            if ((int64_t) s.tokens.size() > d.max_tokens) {
                note = d.drop_long ? ", longer than --seq-len: dropped" : ", longer than --seq-len: truncated";
            }
            printf("== line %lld, sample %zu/%zu: %zu tokens, %lld targets%s\n", (long long) line_no, k + 1,
                   samples.size(), s.tokens.size(), (long long) n_targets, note.c_str());
            std::string out;
            for (size_t i = 0; i < s.tokens.size();) {
                size_t j = i;
                while (j < s.tokens.size() && s.mask[j] == s.mask[i]) {
                    ++j;
                }
                const std::string text = tok->detokenize(std::vector<int32_t>(s.tokens.begin() + (long) i,
                                                                               s.tokens.begin() + (long) j));
                out += s.mask[i] ? mark_open + text + mark_close : text;
                i = j;
            }
            printf("%s\n\n", out.c_str());
        }
    }
    if (shown == 0) {
        throw tc::Error(path + " has no sample at line " + std::to_string(first) + " or after it");
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
        print_usage();
        return argc < 2 ? 1 : 0;
    }
    const std::string cmd = argv[1];
    try {
        Options o(argc, argv, 2);
        if (o.help) {
            print_usage();
            return 0;
        }
        setup_logging(o);
        if (cmd == "info") {
            return cmd_info(o);
        }
        if (cmd == "audit") {
            return cmd_audit(o);
        }
        if (cmd == "train") {
            return cmd_train(o);
        }
        if (cmd == "eval") {
            return cmd_eval(o);
        }
        if (cmd == "render") {
            return cmd_render(o);
        }
        fprintf(stderr, "unknown command '%s'\n\n", cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
