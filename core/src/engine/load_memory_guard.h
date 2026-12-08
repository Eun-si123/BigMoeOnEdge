#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace bmoe::detail {
// Initial Android OpenCL policy, not an LMKD threshold. All observations
// are snapshots: the caller must remeasure after eviction and before the
// next costly phase. Never predict that evicting logical cache bytes freed RAM.
inline constexpr uint64_t opencl_load_reserve = 1024ull * 1024 * 1024;
inline constexpr const char * opencl_load_guard_prefix = "Android OpenCL load memory guard: ";

inline size_t guarded_cache_budget(uint64_t available, size_t budget, uint64_t resident, size_t floor) {
    if (!available || available >= opencl_load_reserve || !budget || floor >= budget) return budget;
    const uint64_t deficit = opencl_load_reserve - available;
    const uint64_t held = std::min<uint64_t>(resident, budget);
    const uint64_t after = held > deficit ? held - deficit : 0;
    return std::min(budget, std::max(std::max<size_t>(1, floor), static_cast<size_t>(after)));
}
}
