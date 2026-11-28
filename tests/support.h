#pragma once

#include "traincpp/traincpp.h"

#include "tiny_model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tct {

// directory for files written by the tests (removed at exit)
const std::string & temp_dir();

// path of a tiny model with the given options (written once per process)
std::string tiny_model(const tc::tiny::TinyModelOptions & opts = {});

bool have_metal();

// backends to run backend-dependent tests on
std::vector<tc::BackendKind> test_backends();

std::unique_ptr<tc::BaseModel> load(const std::string & path, tc::BackendKind backend = tc::BackendKind::CPU);

// logits [n_seqs * n_tokens][n_vocab] of our forward graph (with the adapter when not null)
std::vector<float> our_logits(tc::BaseModel & model, tc::LoraAdapter * adapter, const tc::Batch & batch);

// logits [n_tokens][n_vocab] of one sequence computed by libllama (CPU only), optionally with a LoRA adapter
std::vector<float> llama_logits(const std::string & model_path, const std::vector<int32_t> & tokens,
                                const std::string & adapter_path = "", float adapter_scale = 1.0f);

// a batch of random tokens where every position is a target
tc::Batch random_batch(int64_t n_seqs, int64_t n_tokens, int32_t n_vocab, uint64_t seed);

// max |a - b| / (max |b| + eps)
double rel_max_diff(const std::vector<float> & a, const std::vector<float> & b);
double max_abs(const std::vector<float> & a);

// randomizes the B matrices (and keeps A) so that the adapter changes the model
void randomize_adapter(tc::LoraAdapter & adapter, float scale, uint64_t seed);

// reads / writes all LoRA parameters as one flat vector (A then B per target, in target order)
std::vector<float> get_params(tc::LoraAdapter & adapter);
void               set_params(tc::LoraAdapter & adapter, const std::vector<float> & p);

}  // namespace tct
