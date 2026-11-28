#pragma once

// qwen4exp next-layer expert prefetch (DESIGN-v2b 1.5 L3, 4.2, row Q10). Owner: Q10.
//
// During layer l the GPU applies layer l+1's router to layer l's FFN input (m2) right after
// layer l's own router (same top-k kernel, logits taken as scores, its own host mailbox). The
// host takes those ids without blocking at a few points of layer l's MoE section and hands them
// to ExpertStore::prefetch, which reads the ones in neither tier into the RAM arena's admission
// part at PREFETCH priority (never evicting a busy or claimed slot, never touching VRAM
// membership: I7 rule 1-2 hold, the bits do not change). At layer l+1 the prediction is scored
// against the routed ids (precision logged in the stats line and the bench JSON) and the
// prefetched experts the layer does not route are dropped (read transient, y7).

#include "moe/expert_store.h"

#include <cstdint>

namespace nt::q4x {

struct PrefetchStats {
    uint64_t layers = 0;      // predictions expected (one per layer but the last, per token)
    uint64_t taken = 0;       // predictions read in time and handed to the store
    uint64_t ids = 0;         // predicted ids scored
    uint64_t hits = 0;        // ... routed at the predicted layer
    uint64_t miss_ids = 0;    // predicted ids in no tier or only in RAM when taken (prefetch candidates)
    uint64_t miss_hits = 0;   // ... routed at the predicted layer
    // miss_ids / miss_hits by the prediction's rank (0 = the best score; y7)
    uint64_t rank_miss_ids[16] = {}, rank_miss_hits[16] = {};
};

class NextLayerPrefetch {
public:
    // mail: host address of the prediction mailbox (n_used words, k_router_topk's format, best score first).
    // k (1..n_used, 0 = n_used): only the k best-ranked predictions go to the store (Q4X_PREFETCH_K); all are scored.
    void init(const volatile int32_t* mail, int n_used, int n_expert, int k = 0);
    // Layer `layer`'s prediction launch (one per launch, in launch order) is now expected.
    void expect(int layer);
    // Non-blocking: when every word of the expected launch is in, calls store.prefetch on the
    // predicted ids of that layer and returns true (later calls return false until expect()).
    bool poll(moe::ExpertStore& store);
    // At `layer`'s readback: scores the prediction taken for it against the routed ids, drops its prefetched
    // experts the layer does not route from the store (ExpertStore::drop_predicted: the prefetches are transient) and
    // clears it; a prediction never taken counts as late.
    void score(int layer, const int32_t* ids, moe::ExpertStore& store);
    // After a failed step (Engine::recover): seq = the device counter; nothing expected or taken.
    void resync(uint64_t seq) {
        seq_ = seq;
        want_layer_ = have_layer_ = -1;
    }
    const PrefetchStats& stats() const { return st_; }

private:
    const volatile int32_t* mail_ = nullptr;
    int n_used_ = 0, n_expert_ = 0, k_ = 0;
    uint64_t seq_ = 0;        // launches expected so far (the device counter's value after the last)
    int n_issued_ = 0;        // the taken prediction's ids handed to the store (the first n_issued_ of ids_)
    int want_layer_ = -1;     // expected, not taken yet
    int have_layer_ = -1;     // taken, not scored yet
    int32_t ids_[16] = {};
    uint8_t miss_[16] = {};
    PrefetchStats st_;
};

} // namespace nt::q4x
