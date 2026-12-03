// One quantized matmul timed on one device, for the Vulkan report. See bmoe/probe.h.
//
// On the S22's Adreno 730 the Vulkan backend's quantized matmul measured 0.3x the cores on a prompt
// once its driver created it, where the OpenCL backend measured 1.6x. The planner's probe gives one
// figure per device; this gives one per configuration, so a tile size the vendor default left off can
// be weighed on the device itself, beside the cores and the other backends, on the same product.

#include "bmoe/probe.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <thread>
#include <vector>

namespace bmoe {

namespace {

constexpr ggml_type kWeightType = GGML_TYPE_Q4_K;

struct Product {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * out = nullptr;
    ~Product() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

// a (m x k, q4_K, from `wf`) times b (k x n, f32, from `bf`) on `backend`.
bool build(Product & p, ggml_backend_t backend, int m, int n, int k, const std::vector<float> & wf,
           const std::vector<float> & bf, std::string & err) {
    ggml_init_params ip{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    p.ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(p.ctx, kWeightType, k, m);
    ggml_tensor * b = ggml_new_tensor_2d(p.ctx, GGML_TYPE_F32, k, n);
    p.out = ggml_mul_mat(p.ctx, a, b);
    p.graph = ggml_new_graph(p.ctx);
    ggml_build_forward_expand(p.graph, p.out);
    p.buf = ggml_backend_alloc_ctx_tensors(p.ctx, backend);
    if (!p.buf) {
        err = "its buffers did not allocate";
        return false;
    }
    std::vector<uint8_t> q(ggml_nbytes(a));
    ggml_quantize_chunk(kWeightType, wf.data(), q.data(), 0, m, k, nullptr);
    ggml_backend_tensor_set(a, q.data(), 0, q.size());
    ggml_backend_tensor_set(b, bf.data(), 0, bf.size() * sizeof(float));
    return true;
}

std::vector<float> random_values(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (float & x : v)
        x = u(rng);
    return v;
}

// The product's output, computed on `backend`.
bool run(ggml_backend_t backend, int m, int n, int k, std::vector<float> & out, std::string & err) {
    Product p;
    if (!build(p, backend, m, n, k, random_values((size_t) m * k, 1), random_values((size_t) k * n, 2), err))
        return false;
    if (ggml_backend_graph_compute(backend, p.graph) != GGML_STATUS_SUCCESS) {
        err = "the small product did not compute";
        return false;
    }
    out.resize((size_t) m * n);
    ggml_backend_tensor_get(p.out, out.data(), 0, out.size() * sizeof(float));
    return true;
}

} // namespace

MatmulTiming time_device_matmul(const std::string & device, int vk_tiles, int m, int n, int k, int reps) {
    MatmulTiming t;
    if (vk_tiles != 0) {
        bool forced = false;
        for (size_t r = 0; r < ggml_backend_reg_count(); ++r) {
            using force_fn = void (*)(int);
            if (auto f = (force_fn) ggml_backend_reg_get_proc_address(ggml_backend_reg_get(r),
                                                                       "ggml_backend_vk_force_matmul_tiles")) {
                f(vk_tiles);
                forced = true;
            }
        }
        if (!forced) {
            t.error = "no backend here takes a tile size";
            return t;
        }
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(device.c_str());
    if (!dev) {
        t.error = "no such device";
        return t;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        t.error = "it did not open";
        return t;
    }
    // The cores' figure at half of them, one per pair the way a decode is not starved of I/O lanes;
    // through the registry, as every backend here is reached.
    const auto cpu_threads = [](ggml_backend_t b) {
        using set_fn = void (*)(ggml_backend_t, int);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
        if (auto f = (set_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"))
            f(b, (int) std::max(1u, std::thread::hardware_concurrency() / 2));
    };
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) cpu_threads(backend);

    // Correctness first, on a small product: a fast configuration that is wrong is not a result.
    {
        constexpr int sm = 256, sn = 64, sk = 512;
        std::vector<float> got, ref;
        std::string err;
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_t cpu = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
        if (cpu) cpu_threads(cpu);
        const bool ok = cpu && run(backend, sm, sn, sk, got, err) && run(cpu, sm, sn, sk, ref, err);
        if (cpu) ggml_backend_free(cpu);
        if (!ok) {
            t.error = err.empty() ? "the CPU backend did not open" : err;
            ggml_backend_free(backend);
            return t;
        }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            num += (got[i] - ref[i]) * (double) (got[i] - ref[i]);
            den += ref[i] * (double) ref[i];
        }
        t.nmse = den > 0.0 ? num / den : (num > 0.0 ? 1.0 : 0.0);
    }

    {
        Product p; // freed before the backend it lives on
        std::string err;
        if (!build(p, backend, m, n, k, random_values((size_t) m * k, 3), random_values((size_t) k * n, 4), err)) {
            t.error = err;
        } else {
            std::vector<double> ms;
            for (int i = 0; i < reps + 1; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool done = ggml_backend_graph_compute(backend, p.graph) == GGML_STATUS_SUCCESS;
                ggml_backend_synchronize(backend);
                const double el =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (!done) {
                    t.error = "the product did not compute";
                    break;
                }
                if (i > 0) ms.push_back(el); // the first pays for compiling and the first upload
            }
            if (t.error.empty() && !ms.empty()) {
                std::sort(ms.begin(), ms.end());
                t.ms = ms[ms.size() / 2];
                t.gflops = 2.0 * m * (double) n * k / (t.ms * 1e6);
            }
        }
    }
    ggml_backend_free(backend);
    return t;
}

} // namespace bmoe
