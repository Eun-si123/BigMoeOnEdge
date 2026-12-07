#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <chrono>

// Same deterministic inputs on two independent backends. No graph scheduler
// fallback: unsupported nodes are reported as skips, not device successes.
inline int linear_attention_case(ggml_backend_t backend, int tokens, int heads, int repeat,
                                 bool padded, bool conv, bool combined, std::vector<float> & output, bool model_like=false) {
    auto * c = ggml_init({ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true});
    if (!c) return 1;
    std::vector<ggml_tensor *> inputs;
    auto leaf = [&](int64_t x,int64_t y,int64_t z=1,int64_t w=1) {
        auto * t=ggml_new_tensor_4d(c, GGML_TYPE_F32,x,y,z,w);
        inputs.push_back(t); return t;
    };
    ggml_tensor * y=nullptr;
    if (conv) {
        auto * a=leaf(tokens+3, 3328);
        auto * b=leaf(4,3328);
        y=ggml_ssm_conv(c,a,b);
        if (combined) y=ggml_silu(c,y);
    } else {
        const int d=128, hv=heads*repeat;
        auto view = [&](int h,int pad,int offset) {
            auto * t=leaf(d+pad,h,tokens);
            return pad ? ggml_view_4d(c,t,d,h,tokens,1,t->nb[1],t->nb[2],t->nb[3],offset*sizeof(float)) : t;
        };
        auto * q=view(heads,model_like?8:0,model_like?4:0);
        auto * k=view(heads,model_like?16:0,model_like?8:0);
        if (combined) {
            if(model_like) {
                q=ggml_scale(c,ggml_rms_norm(c,q,1e-6f/d),1.0f/std::sqrt(float(d)));
                k=ggml_scale(c,ggml_rms_norm(c,k,1e-6f/d),1.0f/std::sqrt(float(d)));
            } else { q=ggml_l2_norm(c,q,1e-6f); k=ggml_l2_norm(c,k,1e-6f); }
        }
        auto * v=view(hv,model_like?24:(padded?4:0),model_like?12:0);
        auto * g=leaf(1,hv,tokens), * beta=leaf(1,hv,tokens), * state=leaf(d,d,hv);
        y=ggml_gated_delta_net(c,q,k,v,g,beta,state,1);
    }
    auto * graph=ggml_new_graph(c);
    ggml_build_forward_expand(graph,y);
    auto dev=ggml_backend_get_device(backend);
    for(int i=0;i<ggml_graph_n_nodes(graph);++i) {
        auto * node=ggml_graph_node(graph,i);
        if (!ggml_backend_dev_supports_op(dev,node)) {
            std::printf("SKIP unsupported %s\n",ggml_op_name(node->op));
            ggml_free(c); return 77;
        }
    }
    auto * buffer=ggml_backend_alloc_ctx_tensors(c,backend);
    if (!buffer) { ggml_free(c); return 1; }
    for(size_t j=0;j<inputs.size();++j) {
        auto * t=inputs[j]; std::vector<float> data(ggml_nelements(t));
        for(size_t i=0;i<data.size();++i) {
            float x=std::sin(float(i%8191)*.071f + float(j)*.79f);
            if (model_like) {
                // Independent deterministic values, strong gates, zero initial state.
                uint32_t u=uint32_t(i)+uint32_t(j+1)*0x9e3779b9u;
                u ^= u >> 16; u *= 0x7feb352du; u ^= u >> 15; u *= 0x846ca68bu; u ^= u >> 16;
                x=float(u >> 8)/16777216.0f;
                if (j==3) x=-.01f-40.0f*x;
                else if(j==4) x=.02f+.96f*x;
                else if(j==5) x=0;
                else if(j==2) x=4.0f*(x-.5f);
                else x=.3f*(x-.5f);
            } else if (!conv && j==3) x=-.025f-.45f*std::abs(x);
            else if (!conv && j==4) x=.25f+.6f*std::abs(x);
            else x*=.2f;
            data[i]=x;
        }
        // For the standalone GDN kernel, normalize q/k on the host before
        // uploading identical inputs; the combined case tests device L2 too.
        if (!model_like && !conv && !combined && j<2) {
            for (size_t r=0;r<data.size();r+=128) {
                double sq=0;
                for(size_t i=r;i<r+128;++i) sq+=double(data[i])*data[i];
                double scale=1.0/std::max(std::sqrt(sq),1e-6);
                for(size_t i=r;i<r+128;++i) data[i]=float(data[i]*scale);
            }
        }
        ggml_backend_tensor_set(t,data.data(),0,data.size()*sizeof(float));
    }
    int rc=1;
    if (ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(backend);
        output.resize(ggml_nelements(y));
        ggml_backend_tensor_get(y,output.data(),0,output.size()*sizeof(float));
        rc=0;
        if (model_like) {
            // Separate a warmed graph from allocation, uploads and readback.
            // Direct backend allocation preserves the input leaves between runs.
            double ms[3] = {};
            std::vector<float> repeat_output(output.size());
            for (double & sample : ms) {
                const auto start=std::chrono::steady_clock::now();
                if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) { rc=1; break; }
                ggml_backend_synchronize(backend);
                sample=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                ggml_backend_tensor_get(y,repeat_output.data(),0,repeat_output.size()*sizeof(float));
                if (repeat_output != output) { std::puts("FAIL repeated graph output changed"); rc=1; break; }
            }
            if (!rc) {
                std::sort(ms,ms+3);
                std::printf("%s warm_graph_ms median=%.3f min=%.3f max=%.3f\n",ggml_backend_name(backend),ms[1],ms[0],ms[2]);
            }
        }
    }
    ggml_backend_buffer_free(buffer); ggml_free(c); return rc;
}
inline int compare_linear_attention(ggml_backend_t cpu,ggml_backend_t gpu,int tokens,int heads,int repeat,bool padded,bool conv,bool combined,bool model_like=false) {
    std::printf("START %s tokens=%d heads=%d repeat=%d padded=%d model_like=%d\n",conv?(combined?"SSM_CONV+SILU":"SSM_CONV"):(combined?"GATED_DELTA_NET+L2":"GATED_DELTA_NET"),tokens,heads,repeat,padded,model_like);
    std::vector<float> a,b;
    int hr=linear_attention_case(cpu,tokens,heads,repeat,padded,conv,combined,a,model_like);
    int dr=linear_attention_case(gpu,tokens,heads,repeat,padded,conv,combined,b,model_like);
    if ((hr != 0 && hr != 77) || (dr != 0 && dr != 77)) return 1;
    if (hr == 77 || dr == 77) return 77;
    if(a.empty() || a.size()!=b.size()) return 1;
    // GDN packs attention output and final recurrent state: judge separately.
    size_t boundary=conv?a.size():size_t(128)*heads*repeat*tokens;
    if(boundary>a.size()) return 1;
    auto check=[&](size_t start,size_t end,const char * label) {
        double e=0,n=0,maxerr=0;
        for(size_t i=start;i<end;++i) {
            if(!std::isfinite(a[i])||!std::isfinite(b[i])) return false;
            double d=double(a[i])-b[i]; e+=d*d; n+=double(a[i])*a[i]; maxerr=std::max(maxerr,std::abs(d));
        }
        double nmse=e/std::max(n,1e-20);
        std::printf("%s NMSE=%g max_abs=%g elements=%zu\n",label,nmse,maxerr,end-start);
        return std::isfinite(nmse) && nmse<=.001;
    };
    bool ok=check(0,boundary,"attention/conv");
    if(boundary<a.size()) ok=check(boundary,a.size(),"recurrent-state")&&ok;
    return ok?0:1;
}
