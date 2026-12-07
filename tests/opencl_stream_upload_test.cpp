#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "opencl_linear_attention.h"
#include <string>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using Upload = bool (*)(ggml_tensor *, void *, const void *, size_t);
using Supports = bool (*)(ggml_type);

// Reuse the very same device allocation and graph, including a copied tensor
// header, to expose stale metadata and reuploading with an invalid base.
static int run_case(ggml_backend_t backend, ggml_type type, int width, int k, int m, int rounds, Upload upload) {
    auto * wc = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
    auto * w = ggml_new_tensor_2d(wc, type, k, m);
    ggml_set_name(w, "stream-test.weight");
    auto * wb = ggml_backend_alloc_ctx_tensors(wc, backend);
    if (!wb) { ggml_free(wc); return 1; }
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    void * base = w->extra;
    auto * gc = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
    std::vector<float> original(k*m), dequant(k*m), input(k*width), result(m*width);
    std::vector<unsigned char> encoded(ggml_nbytes(w)), readback(ggml_nbytes(w));
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(float(i) * .023f) + .2f;
    auto encode = [&](int sign) {
        for (size_t i = 0; i < original.size(); ++i)
            original[i] = sign * (.3f + std::sin(float(i) * .017f));
        ggml_quantize_chunk(type, original.data(), encoded.data(), 0, m, k, nullptr);
        const auto * traits = ggml_get_type_traits(type);
        for (int r = 0; r < m; ++r)
            traits->to_float(encoded.data() + size_t(r) * ggml_row_size(type, k), dequant.data() + r*k, k);
    };
    int rc = 1;
    encode(1);
    if (!upload(w, base, encoded.data(), encoded.size())) {
        ggml_free(gc); ggml_backend_buffer_free(wb); ggml_free(wc); return 1;
    }
    ggml_tensor alias = *w;
    auto * x = ggml_new_tensor_2d(gc, GGML_TYPE_F32, k, width);
    auto * y = ggml_mul_mat(gc, &alias, x);
    auto * graph = ggml_new_graph(gc);
    ggml_build_forward_expand(graph, y);
    auto * gb = ggml_backend_alloc_ctx_tensors(gc, backend);
    if (gb) {
        if (!ggml_backend_dev_supports_op(ggml_backend_get_device(backend), y)) {
            rc = 77;
        } else {
            ggml_backend_tensor_set(x, input.data(), 0, input.size()*sizeof(float));
            rc = 0;
            for (int round = 0; round < rounds; ++round) {
                encode(round % 2 ? -1 : 1);
                // The wrong-length request must be rejected before any driver access.
                using Clock = std::chrono::steady_clock;
                const auto t0 = Clock::now();
                const bool uploaded = !upload(w, base, encoded.data(), encoded.size()-1) &&
                                      upload(w, base, encoded.data(), encoded.size()) && w->extra == alias.extra;
                const auto t1 = Clock::now();
                if (!uploaded || ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
                    rc = 1; break;
                }
                ggml_backend_synchronize(backend);
                const auto t2 = Clock::now();
                // A copied header must be recognized as SoA, including on readback.
                ggml_backend_tensor_get(&alias, readback.data(), 0, readback.size());
                if (readback != encoded) {
                    std::printf("FAIL: aliased %s readback differs\n", ggml_type_name(type));
                    rc = 1; break;
                }
                ggml_backend_tensor_get(y, result.data(), 0, result.size()*sizeof(float));
                double err = 0, norm = 0;
                // Large shapes use deterministic, spread-out reference rows and
                // columns, while the small fixture compares the whole matrix.
                // Every returned value must be finite in either case.
                if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); })) {
                    rc = 1; break;
                }
                const int nc = k <= 512 ? width : std::min(width, 16);
                const int nr = k <= 512 ? m : std::min(m, 64);
                for (int ci = 0; ci < nc; ++ci) for (int ri = 0; ri < nr; ++ri) {
                    const int c = ci * width / nc, r = ri * m / nr;
                    double ref = 0;
                    for (int i = 0; i < k; ++i) ref += dequant[r*k+i] * input[c*k+i];
                    double diff = double(result[c*m+r]) - ref;
                    err += diff*diff; norm += ref*ref;
                }
                const double nmse = err / norm;
                std::printf("%s K=%d M=%d width=%d round=%d NMSE=%g upload_ms=%.3f compute_ms=%.3f\n",
                            ggml_type_name(type), k, m, width, round, nmse,
                            std::chrono::duration<double, std::milli>(t1-t0).count(),
                            std::chrono::duration<double, std::milli>(t2-t1).count());
                if (!std::isfinite(nmse) || nmse > .005) { rc = 1; break; }
            }
        }
        ggml_backend_buffer_free(gb);
    }
    ggml_free(gc); ggml_backend_buffer_free(wb); ggml_free(wc);
    return rc;
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc > 2) return 2;
    const bool cpu_only = argc == 2 && std::strcmp(argv[1], "--cpu-only") == 0;
    if (argc == 2 && !cpu_only) {
        // Isolate OpenCL: an unrelated Vulkan driver must not abort this probe.
        if (!ggml_backend_load(argv[1])) return 77;
        std::string cpu_path(argv[1]);
        const auto slash=cpu_path.find_last_of('/');
        cpu_path=(slash==std::string::npos?std::string():cpu_path.substr(0,slash+1))+"libggml-cpu-android_armv8.0_1.so";
        if (!ggml_backend_load(cpu_path.c_str())) return 1;
    } else {
        ggml_backend_load_all();
    }
    auto cpu_dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto cpu=cpu_dev?ggml_backend_dev_init(cpu_dev,nullptr):nullptr;
    if (!cpu) return 1;
    auto linear_suite=[&](ggml_backend_t candidate) {
        int pass=0,fail=0,skip=0;
        auto tally=[&](int rc){ if(rc==77) ++skip; else if(rc) ++fail; else ++pass; };
        for(int t:{1,64,256}) {
            for (bool combined : {false, true}) {
                tally(compare_linear_attention(cpu,candidate,t,16,2,false,false,combined));
                tally(compare_linear_attention(cpu,candidate,t,16,2,true,false,combined));
                tally(compare_linear_attention(cpu,candidate,t,0,0,false,true,combined));
                tally(compare_linear_attention(cpu,candidate,t,16,2,true,false,combined,true));
            }
        }
        std::printf("Linear attention cases: passed=%d failed=%d skipped=%d\n",pass,fail,skip);
        return fail?1:skip?77:0;
    };
    if(cpu_only) { int rc=linear_suite(cpu); ggml_backend_free(cpu); return rc; }
    int tested = 0, failures = 0, skipped = 0, linear_status = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        auto reg = ggml_backend_dev_backend_reg(dev);
        if (!reg || std::strcmp(ggml_backend_reg_name(reg), "OpenCL") != 0) continue;
        auto upload = reinterpret_cast<Upload>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_opencl_stream_upload"));
        auto supports = reinterpret_cast<Supports>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_opencl_stream_upload_supports"));
        if (!upload || !supports) { std::puts("OpenCL stream upload seam missing"); return 1; }
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) return 1;
        for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
            if (!supports(type)) { ++failures; continue; }
            for (int k : {512, 2048}) for (int width : {1, 32, 512}) {
                const int m = k == 512 ? 128 : 2048;
                std::printf("START %s K=%d M=%d width=%d\n", ggml_type_name(type), k, m, width);
                int rc = run_case(backend, type, width, k, m, k == 512 ? 6 : 3, upload);
                if (rc == 77) {
                    ++skipped;
                    std::printf("SKIP unsupported op %s K=%d width=%d\n", ggml_type_name(type), k, width);
                } else { ++tested; if (rc) ++failures; }
            }
        }
        int lr=linear_suite(backend);
        if(lr==1 || (lr==77 && linear_status==0)) linear_status=lr;
        ggml_backend_free(backend);
    }
    ggml_backend_free(cpu);
    std::printf("OpenCL actual device cases: %d, failures: %d, skipped: %d\n", tested, failures, skipped);
    return failures || linear_status==1 ? 1 : tested && !skipped && !linear_status ? 0 : 77;
}
