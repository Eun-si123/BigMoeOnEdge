#include "prefill_trace.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <limits>
#include <string>
#include <vector>
int main() {
    ggml_backend_load_all();
    auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if(!dev) return 1;
    auto cpu=ggml_backend_dev_init(dev,nullptr);
    auto * ctx=ggml_init({ggml_tensor_overhead()*8,nullptr,true});
    auto * x=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,512);
    auto * y=ggml_add(ctx,x,x);
    auto * z=ggml_mul(ctx,y,y);
    ggml_set_name(y,"attn_out-0"); ggml_set_name(z,"layer_out-0");
    auto * buf=ggml_backend_alloc_ctx_tensors(ctx,cpu);
    if(!buf) return 2;
    std::vector<float> a(512,1), b(512,2);
    bmoe::PrefillTrace trace;
    trace.begin(false);
    ggml_backend_tensor_set(y,a.data(),0,2048); trace.observe(y);
    ggml_backend_tensor_set(z,a.data(),0,2048); trace.observe(z,0);
    trace.begin(true);
    // Reverse order to exercise key matching instead of traversal index.
    ggml_backend_tensor_set(z,b.data(),0,2048); trace.observe(z,0);
    ggml_backend_tensor_set(y,a.data(),0,2048); trace.observe(y);
    auto report=trace.report();
    std::puts(report.c_str());
    bool ok=report.find("First sampled divergence: layer_out-0")!=std::string::npos &&
        report.find("matched=2")!=std::string::npos && report.find("layer=0:1")!=std::string::npos;
    bmoe::PrefillTrace same;
    same.begin(false); same.observe(y); same.begin(true); same.observe(y);
    ok &= same.report().find("No sampled node exceeded")!=std::string::npos;
    bmoe::PrefillTrace missing;
    missing.begin(false); missing.observe(y); missing.begin(true); missing.observe(z);
    ok &= missing.report().find("missing-host-keys=1")!=std::string::npos;
    bmoe::PrefillTrace nan;
    nan.begin(false); nan.observe(y); nan.begin(true);
    a[0]=std::numeric_limits<float>::quiet_NaN();
    ggml_backend_tensor_set(y,a.data(),0,2048); nan.observe(y);
    ok &= nan.report().find("finite=0")!=std::string::npos;
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(cpu);
    return ok?0:1;
}
