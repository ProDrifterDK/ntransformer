// qwen4exp next-layer expert prefetch (DESIGN-v2b 1.5 L3, row Q10). Owner: Q10. See q4x_prefetch.h.

#include "q4x_prefetch.h"

#include "q4x_moe.h"

#include <algorithm>
#include <stdexcept>

namespace nt::q4x {

void NextLayerPrefetch::init(const volatile int32_t* mail, int n_used, int n_expert, int k) {
    if (!mail || n_used < 1 || n_used > 16 || n_expert < n_used || k < 0 || k > n_used)
        throw std::invalid_argument("prefetch: bad mailbox, n_used or k");
    k_ = k ? k : n_used;
    mail_ = mail;
    n_used_ = n_used;
    n_expert_ = n_expert;
}

void NextLayerPrefetch::expect(int layer) {
    ++seq_;
    ++st_.layers;
    want_layer_ = layer;
}

bool NextLayerPrefetch::poll(moe::ExpertStore& store) {
    if (want_layer_ < 0) return false;
    int32_t ids[16];
    int n = 0;
    for (int k = 0; k < n_used_; ++k) {
        const int id = router_mail_id(__atomic_load_n(mail_ + k, __ATOMIC_ACQUIRE), seq_);
        if (id == -2) return false;                    // this launch's word not in yet
        if (id < 0 || id >= n_expert_) continue;       // NaN scores: no id
        ids[n++] = id;
    }
    have_layer_ = want_layer_;
    want_layer_ = -1;
    for (int k = 0; k < 16; ++k) {
        ids_[k] = k < n ? ids[k] : -1;
        miss_[k] = k < n && !store.in_vram(have_layer_, ids[k]);
    }
    ++st_.taken;
    // transient, in rank order: score() drops the ones the layer does not route (y7)
    n_issued_ = std::min(n, k_);
    if (n) store.prefetch(have_layer_, ids, n_issued_, true, true);
    return true;
}

void NextLayerPrefetch::score(int layer, const int32_t* ids, moe::ExpertStore& store) {
    if (want_layer_ == layer) want_layer_ = -1;   // late: the routed ids are here first
    if (have_layer_ != layer) return;
    have_layer_ = -1;
    // The prefetched experts this layer does not route leave the arena now, or are never read when still queued, so
    // wrong guesses do not keep admission slots (they evicted the experts later requests hit: y7, P512 prompt reads
    // 9.58 -> 9.84 GB after a prefetching decode). The routed ones stay as regular arena entries.
    if (n_issued_) store.drop_predicted(layer, ids_, n_issued_, ids, n_used_);
    for (int k = 0; k < n_used_ && ids_[k] >= 0; ++k) {
        bool routed = false;
        for (int j = 0; j < n_used_; ++j) routed = routed || ids[j] == ids_[k];
        ++st_.ids;
        st_.hits += routed;
        if (miss_[k]) {
            ++st_.miss_ids;
            st_.miss_hits += routed;
            ++st_.rank_miss_ids[k];
            st_.rank_miss_hits[k] += routed;
        }
    }
}

} // namespace nt::q4x
