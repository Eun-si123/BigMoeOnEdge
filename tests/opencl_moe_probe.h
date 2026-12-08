#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace moe_probe {
using Clock = std::chrono::steady_clock;
using Upload = bool (*)(ggml_tensor *,void *,const void *,size_t);
inline double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
inline uint32_t hash(uint32_t x) {
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
struct Graph {
    ggml_context * wc=nullptr,*gc=nullptr;
    ggml_backend_buffer_t wb=nullptr,gb=nullptr;
    ggml_tensor * w=nullptr,*x=nullptr,*ids=nullptr,*y=nullptr;
    ggml_tensor alias{};
    ggml_cgraph * graph=nullptr;
    void * base=nullptr;
    ggml_backend_t backend;
    Upload upload;
    Graph(ggml_backend_t b,Upload u):backend(b),upload(u){}
    Graph(const Graph&)=delete;
    Graph& operator=(const Graph&)=delete;
    ~Graph() {
        if(gb)ggml_backend_buffer_free(gb);
        if(gc)ggml_free(gc);
        if(wb)ggml_backend_buffer_free(wb);
        if(wc)ggml_free(wc);
    }
    bool init(ggml_type type,int k,int m,int experts,int top,int tokens,int channels,
              const std::vector<unsigned char>& bytes) {
        wc=ggml_init({ggml_tensor_overhead()*4,nullptr,true});
        gc=ggml_init({ggml_tensor_overhead()*12+ggml_graph_overhead(),nullptr,true});
        if(!wc||!gc)return false;
        w=ggml_new_tensor_3d(wc,type,k,m,experts);
        ggml_set_name(w,"as.bmoe.s22.moe.diagnostic");
        wb=ggml_backend_alloc_ctx_tensors(wc,backend);
        if(!wb)return false;
        ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        base=w->extra;
        if(!write(bytes))return false;
        alias=*w;
        x=ggml_new_tensor_3d(gc,GGML_TYPE_F32,k,channels,tokens);
        // Real top-k router views retain the full expert-count row stride.
        ids=ggml_new_tensor_2d(gc,GGML_TYPE_I32,experts,tokens);
        auto * used=ggml_view_2d(gc,ids,top,tokens,ids->nb[1],0);
        y=ggml_mul_mat_id(gc,&alias,x,used);
        if(!ggml_backend_dev_supports_op(ggml_backend_get_device(backend),y)){
            std::puts("UNSUPPORTED direct expert graph");
            return false;
        }
        graph=ggml_new_graph(gc);
        ggml_build_forward_expand(graph,y);
        gb=ggml_backend_alloc_ctx_tensors(gc,backend);
        return gb!=nullptr;
    }
    bool write(const std::vector<unsigned char>& bytes) {
        if(upload)return upload(w,base,bytes.data(),bytes.size());
        ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());return true;
    }
    bool execute(const std::vector<float>& input,const std::vector<int32_t>& route,
                 std::vector<float>& output,double& median) {
        ggml_backend_tensor_set(x,input.data(),0,input.size()*sizeof(float));
        ggml_backend_tensor_set(ids,route.data(),0,route.size()*sizeof(int32_t));
        output.resize(size_t(ggml_nelements(y)));
        double timings[3]={};
        // Warm once, compare each timed repetition to its predecessor.
        std::vector<float> previous;
        for(int r=-1;r<3;++r) {
            auto t=Clock::now();
            if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)return false;
            ggml_backend_synchronize(backend);
            if(r>=0)timings[r]=ms(t);
            ggml_backend_tensor_get(y,output.data(),0,output.size()*sizeof(float));
            if(!std::all_of(output.begin(),output.end(),[](float f){return std::isfinite(f);}))return false;
            if(!previous.empty() && output!=previous){
                std::puts("FAIL repeated graph output changed");
                return false;
            }
            previous=output;
        }
        std::sort(timings,timings+3);median=timings[1];return true;
    }
};
inline double distance(const std::vector<float>& a,const std::vector<float>& b) {
    double err=0,den=0;
    for(size_t i=0;i<a.size();++i){double d=double(a[i])-b[i];err+=d*d;den+=double(a[i])*a[i];}
    return err/std::max(den,1e-20);
}
inline double oracle(ggml_type type,const std::vector<unsigned char>& bytes,
                     const std::vector<float>& input,const std::vector<int32_t>& route,
                     const std::vector<float>& actual,int k,int m,int experts,int top,int tokens,int channels) {
    const auto * traits=ggml_get_type_traits(type);
    std::vector<float> row(k);
    double err=0,den=0;
    const int nt=std::min(tokens,16),nr=std::min(m,32);
    const size_t stride=ggml_row_size(type,k);
    for(int ti=0;ti<nt;++ti)for(int j=0;j<top;++j)for(int ri=0;ri<nr;++ri){
        const int t=ti*tokens/nt,r=ri*m/nr,e=route[t*experts+j];
        traits->to_float(bytes.data()+(size_t(e)*m+r)*stride,row.data(),k);
        const float * x=input.data()+(size_t(t)*channels+j%channels)*k;
        double ref=0;
        for(int i=0;i<k;++i)ref+=double(row[i])*x[i];
        double d=ref-actual[(size_t(t)*top+j)*m+r];err+=d*d;den+=ref*ref;
    }
    return err/std::max(den,1e-20);
}
inline bool run_case(ggml_backend_t cpu,ggml_backend_t gpu,Upload upload,
                     ggml_type type,int k,int m,int tokens,int channels) {
    constexpr int experts=16,top=8;
    std::printf("START expert %s K=%d M=%d tokens=%d channels=%d experts=%d top=%d\n",
                ggml_type_name(type),k,m,tokens,channels,experts,top);
    std::vector<unsigned char> bytes(ggml_row_size(type,k)*m*experts),readback(bytes.size());
    std::vector<float> source(size_t(k)*m),input(size_t(k)*channels*tokens),a,b;
    std::vector<int32_t> route(size_t(experts)*tokens,-1);
    auto fill=[&](int round){
        for(int e=0;e<experts;++e){
            for(size_t i=0;i<source.size();++i)
                source[i]=(int(hash(uint32_t(i)+uint32_t(e)*0x9e3779b9u+uint32_t(round)*32189u)%4096)-2048)/2048.f;
            ggml_quantize_chunk(type,source.data(),bytes.data()+size_t(e)*m*ggml_row_size(type,k),0,m,k,nullptr);
        }
        for(size_t i=0;i<input.size();++i)
            input[i]=(int(hash(uint32_t(i)+uint32_t(round)*991u+817u)%4096)-2048)/2048.f;
        for(int t=0;t<tokens;++t)for(int j=0;j<top;++j)
            route[t*experts+j]=(t*3+j*5+round*7)%experts;
    };
    fill(0);
    Graph ref(cpu,nullptr),candidate(gpu,upload);
    if(!ref.init(type,k,m,experts,top,tokens,channels,bytes))return false;
    if(gpu&&!candidate.init(type,k,m,experts,top,tokens,channels,bytes))return false;
    for(int round=0;round<2;++round){
        fill(round);
        if(!ref.write(bytes)||ref.w->extra!=ref.alias.extra)return false;
        double cpu_ms=0,gpu_ms=0,upload_ms=0;
        if(!ref.execute(input,route,a,cpu_ms))return false;
        double cpu_error=oracle(type,bytes,input,route,a,k,m,experts,top,tokens,channels);
        if(!std::isfinite(cpu_error)||cpu_error>.005)return false;
        if(!gpu){
            std::printf("CPU control round=%d oracle_NMSE=%g median_ms=%.3f\n",round,cpu_error,cpu_ms);
            continue;
        }
        auto t=Clock::now();
        if(!candidate.write(bytes)||candidate.w->extra!=candidate.alias.extra)return false;
        upload_ms=ms(t);
        ggml_backend_tensor_get(&candidate.alias,readback.data(),0,readback.size());
        if(readback!=bytes){
            auto it=std::mismatch(bytes.begin(),bytes.end(),readback.begin());
            std::printf("FAIL byte readback offset=%zu\n",size_t(it.first-bytes.begin()));return false;
        }
        if(!candidate.execute(input,route,b,gpu_ms))return false;
        double cross=distance(a,b),error=oracle(type,bytes,input,route,b,k,m,experts,top,tokens,channels);
        std::printf("round=%d readback=exact CPU_NMSE=%g GPU_NMSE=%g cross_NMSE=%g cpu_ms=%.3f gpu_ms=%.3f upload_ms=%.3f\n",
                    round,cpu_error,error,cross,cpu_ms,gpu_ms,upload_ms);
        if(!std::isfinite(cross)||!std::isfinite(error)||cross>.005||error>.005)return false;
    }
    return true;
}
// Probe the actual support predicate before any allocation or kernel execution.
inline bool supports_named(ggml_backend_dev_t dev,const char * name) {
    auto * c=ggml_init({ggml_tensor_overhead()*8,nullptr,true});
    if(!c)return false;
    auto * w=ggml_new_tensor_3d(c,GGML_TYPE_Q4_K,2048,512,16);
    ggml_set_name(w,name);
    auto * x=ggml_new_tensor_3d(c,GGML_TYPE_F32,2048,1,1);
    auto * ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,8,1);
    auto * y=ggml_mul_mat_id(c,w,x,ids);
    bool supported=ggml_backend_dev_supports_op(dev,y);
    ggml_free(c);return supported;
}
inline int suite(ggml_backend_t cpu,ggml_backend_t gpu,Upload upload) {
    auto reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto threads=reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads"));
    if(!threads)return 1;
    int pass=0,fail=0;
    for(int tokens:{1,32,64}){
        threads(cpu,tokens==1?2:4);
        for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K}){
            for(int down:{0,1}){
                bool ok=run_case(cpu,gpu,upload,type,down?512:2048,down?2048:512,tokens,down?8:1);
                if(ok)++pass;else ++fail;
            }
        }
    }
    std::printf("Expert matmul %s cases: passed=%d failed=%d\n",gpu?"OpenCL":"CPU oracle control",pass,fail);
    return fail?1:0;
}
}
