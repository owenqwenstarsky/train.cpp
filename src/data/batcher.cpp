#include "traincpp/data.h"

#include <algorithm>
#include <numeric>

namespace tc {

Batch Batcher::make_batch(const std::vector<const Sample *> & samples, int64_t max_tokens, int32_t pad_token) {
    if (samples.empty()) {
        throw Error("cannot build an empty batch");
    }
    // inputs are tokens[0 .. n-1), position i predicts tokens[i + 1]
    int64_t T = 0;
    for (const Sample * s : samples) {
        T = std::max<int64_t>(T, std::min<int64_t>((int64_t) s->tokens.size() - 1, max_tokens));
    }
    T = std::max<int64_t>(T, 1);

    Batch b;
    b.n_seqs   = (int64_t) samples.size();
    b.n_tokens = T;
    b.tokens.assign(b.n_seqs * T, pad_token);
    b.labels.assign(b.n_seqs * T, -1);
    for (int64_t r = 0; r < b.n_seqs; ++r) {
        const Sample & s = *samples[r];
        const int64_t n = std::min<int64_t>((int64_t) s.tokens.size() - 1, T);
        for (int64_t i = 0; i < n; ++i) {
            b.tokens[r * T + i] = s.tokens[i];
            if (s.mask[i + 1]) {
                b.labels[r * T + i] = s.tokens[i + 1];
            }
        }
    }
    return b;
}

Batcher::Batcher(const std::vector<Sample> & samples, int64_t micro_batch, int64_t max_tokens, uint64_t seed, bool shuffle,
                 int32_t pad_token)
    : samples_(samples), micro_batch_(micro_batch), max_tokens_(max_tokens), seed_(seed), shuffle_(shuffle), pad_token_(pad_token) {
    if (samples.empty()) {
        throw Error("no samples to batch");
    }
    if (micro_batch <= 0) {
        throw Error("micro_batch must be positive");
    }
    build_epoch();
}

void Batcher::build_epoch() {
    std::vector<int64_t> idx(samples_.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937_64 rng(seed_ + (uint64_t) epoch_ * 0x9e3779b97f4a7c15ull);
    if (shuffle_) {
        std::shuffle(idx.begin(), idx.end(), rng);
    }
    // sort windows of shuffled samples by length so that batches need little padding, then shuffle the batches
    const size_t window = (size_t) micro_batch_ * 64;
    for (size_t i = 0; i < idx.size(); i += window) {
        const size_t j = std::min(idx.size(), i + window);
        std::stable_sort(idx.begin() + (long) i, idx.begin() + (long) j,
                         [&](int64_t a, int64_t b) { return samples_[a].tokens.size() < samples_[b].tokens.size(); });
    }
    order_.clear();
    for (size_t i = 0; i < idx.size(); i += (size_t) micro_batch_) {
        const size_t j = std::min(idx.size(), i + (size_t) micro_batch_);
        order_.emplace_back(idx.begin() + (long) i, idx.begin() + (long) j);
    }
    if (shuffle_) {
        std::shuffle(order_.begin(), order_.end(), rng);
    }
}

Batch Batcher::next() {
    if (pos_ >= (int64_t) order_.size()) {
        epoch_++;
        pos_ = 0;
        build_epoch();
    }
    std::vector<const Sample *> ss;
    for (int64_t i : order_[pos_]) {
        ss.push_back(&samples_[i]);
    }
    pos_++;
    return make_batch(ss, max_tokens_, pad_token_);
}

void Batcher::set_state(int64_t epoch, int64_t pos) {
    epoch_ = epoch;
    build_epoch();
    pos_ = std::clamp<int64_t>(pos, 0, (int64_t) order_.size());
}

}  // namespace tc
