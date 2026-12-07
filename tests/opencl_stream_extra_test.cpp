#include "ggml-opencl-stream-extra.h"

#include <cstdio>
#include <vector>

// Exercise the exact ownership helper used by the OpenCL backend without
// requiring a device. Each live handle must be released exactly once.
struct Extra {
    int handle = 0;
    static int releases[16];
    ~Extra() { reset(); }
    void reset() {
        if (handle) {
            ++releases[handle];
            handle = 0;
        }
    }
};
int Extra::releases[16] = {};

int main() {
    auto * stable = new Extra;
    auto * fresh = new Extra;
    stable->handle = 1;
    std::vector<Extra *> used{stable}, pool;
    const auto * alias = stable;
    for (int h = 2; h <= 10; ++h) {
        if (!pool.empty()) {
            fresh = pool.back();
            pool.pop_back();
        }
        fresh->handle = h;
        used.push_back(fresh);
        ggml_opencl_stream_replace_extra(stable, fresh, used, pool);
        if (alias != stable || alias->handle != h || fresh->handle != 0 ||
            used.size() != 1 || used[0] != stable || pool.size() != 1 ||
            Extra::releases[h - 1] != 1 || Extra::releases[h] != 0) return 1;
    }
    ggml_tensor weight{}, alias_header{}, view{}, aos{};
    weight.extra = stable;
    alias_header.extra = weight.extra;
    view.view_src = &alias_header;
    aos.extra = fresh;
    std::unordered_set<const void *> soa{stable};
    if (!ggml_opencl_soa_has_extra(soa, &weight) ||
        !ggml_opencl_soa_has_extra(soa, &alias_header) ||
        !ggml_opencl_soa_has_extra(soa, &view) ||
        ggml_opencl_soa_has_extra(soa, &aos) ||
        ggml_opencl_soa_has_extra(soa, nullptr)) return 3;
    soa.clear();
    if (ggml_opencl_soa_has_extra(soa, &view)) return 4;
    delete stable;
    delete pool[0];
    for (int h = 1; h <= 10; ++h)
        if (Extra::releases[h] != 1) return 2;
    std::puts("PASS: stable alias, bounded extra pool, every handle released once");
    return 0;
}
