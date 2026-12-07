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
    auto * inactive=ggml_dup(ctx,x);
    ggml_set_name(inactive,"inactive_branch");
    y->flags |= GGML_TENSOR_FLAG_COMPUTE; z->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_set_name(y,"attn_out-0"); ggml_set_name(z,"layer_out-0");
    auto * buf=ggml_backend_alloc_ctx_tensors(ctx,cpu);
    if(!buf) return 2;
    std::vector<float> a(512,1), b(512,2);
    bmoe::PrefillTrace trace;
    trace.begin(false);
    trace.observe(inactive);
    ggml_backend_tensor_set(y,a.data(),0,2048); trace.observe(y);
    ggml_backend_tensor_set(z,a.data(),0,2048); trace.observe(z,0);
    trace.begin(true);
    trace.observe(inactive);
    // Reverse order to exercise key matching instead of traversal index.
    ggml_backend_tensor_set(z,b.data(),0,2048); trace.observe(z,0);
    ggml_backend_tensor_set(y,a.data(),0,2048); trace.observe(y);
    auto report=trace.report();
    std::puts(report.c_str());
    bool ok=report.find("First sampled divergence: layer_out-0")!=std::string::npos &&
        report.find("inactive_branch")==std::string::npos && report.find("matched=2")!=std::string::npos && report.find("layer=0:1")!=std::string::npos;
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
    ggml_backend_buffer_free(buf); ggml_free(ctx);
    auto * gc=ggml_init({ggml_tensor_overhead()*16+ggml_graph_overhead(),nullptr,true});
    auto * q=ggml_new_tensor_4d(gc,GGML_TYPE_F32,16,1,2,1);
    auto * k=ggml_dup_tensor(gc,q);
    auto * padded=ggml_new_tensor_4d(gc,GGML_TYPE_F32,20,1,2,1);
    auto * v=ggml_view_4d(gc,padded,16,1,2,1,padded->nb[1],padded->nb[2],padded->nb[3],sizeof(float)*2);
    auto * g=ggml_new_tensor_4d(gc,GGML_TYPE_F32,1,1,2,1);
    auto * beta=ggml_dup_tensor(gc,g);
    auto * state=ggml_new_tensor_4d(gc,GGML_TYPE_F32,16,16,1,1);
    auto * out=ggml_gated_delta_net(gc,q,k,v,g,beta,state,1);
    auto * graph=ggml_new_graph(gc); ggml_build_forward_expand(graph,out);
    auto * gb=ggml_backend_alloc_ctx_tensors(gc,cpu);
    if(!gb) return 2;
    for(auto * t:{q,k,padded,g,beta,state}) {
        std::vector<float> d(size_t(ggml_nelements(t)));
        for(size_t i=0;i<d.size();++i) d[i]=float(i%13+1)*.01f;
        if(t==g) for(auto & e:d) e=-e;
        ggml_backend_tensor_set(t,d.data(),0,d.size()*sizeof(float));
    }
    std::vector<float> logical;
    ok &= bmoe::gdn_logical_f32(v,logical) && logical.size()==32 &&
        std::abs(logical[0]-.03f)<1e-6f && std::abs(logical[16]-.10f)<1e-6f;
    if (ggml_backend_graph_compute(cpu,graph)!=GGML_STATUS_SUCCESS) return 2;
    std::vector<float> actual(size_t(ggml_nelements(out)));
    ggml_backend_tensor_get(out,actual.data(),0,actual.size()*sizeof(float));
    const auto oracle=bmoe::gdn_same_input_reference(out,actual);
    std::puts(oracle.c_str());
    ok &= oracle.find("attention: NMSE=0 ")!=std::string::npos && oracle.find("state: NMSE=0 ")!=std::string::npos;
    actual[0]+=1.0f;
    const auto injected=bmoe::gdn_same_input_reference(out,actual);
    ok &= injected.find("attention: NMSE=0 ")==std::string::npos && injected.find("state: NMSE=0 ")!=std::string::npos;
    ggml_backend_buffer_free(gb); ggml_free(gc); ggml_backend_free(cpu);
    return ok?0:1;
}
