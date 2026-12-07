#pragma once
// Compare the first device GDN against CPU on identical logical input values.
// GDN is not an in-place op in ggml's allocator, so its inputs remain readable
// at the synchronized eval callback, before subsequent nodes reuse storage.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace bmoe {
inline std::string gdn_distance(const float * a, const float * b, size_t n) {
    if (!n) return "empty";
    double e=0, ref=0, peak=0;
    size_t nonfinite=0;
    for(size_t i=0;i<n;++i) {
        if(!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++nonfinite; continue; }
        double d=double(a[i])-b[i];
        e+=d*d; ref+=double(a[i])*a[i]; peak=std::max(peak,std::abs(d));
    }
    std::ostringstream s;
    s << "NMSE=" << e/std::max(ref,1e-20) << " max_abs=" << peak << " ref_sq=" << ref
      << " nonfinite=" << nonfinite << " n=" << n;
    return s.str();
}
inline bool gdn_logical_f32(const ggml_tensor * t, std::vector<float> & out) {
    constexpr size_t max_bytes=8*1024*1024;
    if (!t || t->type!=GGML_TYPE_F32 || !t->data || !t->buffer ||
        t->nb[0]!=sizeof(float) || ggml_nbytes(t)>max_bytes ||
        ggml_nelements(t)<=0 || size_t(ggml_nelements(t))>max_bytes/sizeof(float)) return false;
    out.resize(size_t(ggml_nelements(t)));
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t,out.data(),0,out.size()*sizeof(float)); return true;
    }
    std::vector<unsigned char> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t,raw.data(),0,raw.size());
    size_t pos=0, row=size_t(t->ne[0])*sizeof(float);
    for (int64_t w=0;w<t->ne[3];++w) for(int64_t z=0;z<t->ne[2];++z) for(int64_t y=0;y<t->ne[1];++y) {
        size_t off=size_t(w)*t->nb[3]+size_t(z)*t->nb[2]+size_t(y)*t->nb[1];
        if(off>raw.size() || row>raw.size()-off) return false;
        std::memcpy(out.data()+pos,raw.data()+off,row); pos+=size_t(t->ne[0]);
    }
    return true;
}
inline std::string gdn_same_input_reference(const ggml_tensor * node, const std::vector<float> & device_output) {
    if(!node || node->op!=GGML_OP_GATED_DELTA_NET || node->op_params[0]!=1)
        return "GDN same-input CPU reference skipped: only K=1 supported";
    auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if(!dev) return "GDN same-input CPU reference skipped: no CPU backend";
    using Backend=std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)>;
    using Context=std::unique_ptr<ggml_context,decltype(&ggml_free)>;
    using Buffer=std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)>;
    Backend cpu(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    Context ctx(ggml_init({ggml_tensor_overhead()*10+ggml_graph_overhead(),nullptr,true}),ggml_free);
    if(!cpu || !ctx) return "GDN same-input CPU reference allocation failed";
    ggml_tensor * in[6]={};
    std::vector<float> values[6];
    size_t total=0;
    for(int i=0;i<6;++i) {
        auto * src=node->src[i];
        if(!gdn_logical_f32(src,values[i])) return "GDN same-input CPU reference skipped: unreadable input "+std::to_string(i);
        total+=values[i].size()*sizeof(float);
        if(total>16*1024*1024) return "GDN same-input CPU reference skipped: input budget";
        in[i]=ggml_new_tensor_4d(ctx.get(),GGML_TYPE_F32,src->ne[0],src->ne[1],src->ne[2],src->ne[3]);
    }
    auto * ref=ggml_gated_delta_net(ctx.get(),in[0],in[1],in[2],in[3],in[4],in[5],1);
    auto * graph=ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph,ref);
    Buffer buf(ggml_backend_alloc_ctx_tensors(ctx.get(),cpu.get()),ggml_backend_buffer_free);
    if(!buf) return "GDN same-input CPU reference buffer allocation failed";
    for(int i=0;i<6;++i) ggml_backend_tensor_set(in[i],values[i].data(),0,values[i].size()*sizeof(float));
    if(ggml_backend_graph_compute(cpu.get(),graph)!=GGML_STATUS_SUCCESS) return "GDN same-input CPU reference compute failed";
    std::vector<float> result(size_t(ggml_nelements(ref)));
    ggml_backend_tensor_get(ref,result.data(),0,result.size()*sizeof(float));
    size_t boundary=size_t(ggml_nelements(in[2]));
    if(result.size()!=device_output.size() || boundary>=result.size()) return "GDN same-input CPU reference shape mismatch";
    return "GDN same-input CPU reference attention: "+gdn_distance(result.data(),device_output.data(),boundary)+
        "\nGDN same-input CPU reference state: "+gdn_distance(result.data()+boundary,device_output.data()+boundary,result.size()-boundary);
}
}
