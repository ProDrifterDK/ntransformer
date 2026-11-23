#pragma once

// Placement planner for MoE models: plan_moe(MoeFootprint, HwProbe, Overrides) -> Plan, pure, no
// allocation; dense and tiny models never call it (DESIGN-v2b 3.1). Owners: S9, Q8b (prefill part).

namespace nt::moe {
} // namespace nt::moe
