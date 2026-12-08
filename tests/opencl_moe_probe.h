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
using RawRead = bool (*)(const ggml_tensor *,int,void *,size_t);
using Refill = bool (*)(ggml_tensor *,int,const void *,size_t);
using Batch = bool (*)(ggml_tensor *,const uint32_t *,size_t,const void *,size_t);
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
// Independent host layout oracle: index each logical quant by its GGUF
// block/group/element coordinates, not by the device packing algorithm.
inline bool raw_layout(const ggml_tensor * w,RawRead read,const std::vector<unsigned char>& bytes) {
    if(!read)return false;
    const int k=int(w->ne[0]),m=int(w->ne[1]),experts=int(w->ne[2]),kb=k/256;
    const bool q4=w->type==GGML_TYPE_Q4_K,q5=w->type==GGML_TYPE_Q5_K;
    const int block=q4?144:q5?176:210,scale_n=q4||q5?12:16,high_n=q4?0:q5?32:64;
    const size_t count=size_t(kb)*m*experts;
    if(bytes.size()!=count*block)return false;
    std::vector<unsigned char> parts[5];
    parts[0].resize(count*128);parts[1].resize(count*high_n);
    parts[2].resize(count*2);if(q4||q5)parts[3].resize(count*2);
    parts[4].resize(count*scale_n);
    for(int e=0;e<experts;++e)for(int r=0;r<m;++r)for(int b=0;b<kb;++b){
        size_t row_block=(size_t(e)*m+r)*kb+b;
        size_t dst=(size_t(e)*kb+b)*m+r;
        const auto * src=bytes.data()+row_block*block;
        const auto * q=src+(q4?16:q5?48:0);
        const auto * h=src+(q5?16:128);
        std::memcpy(parts[2].data()+dst*2,src+(q4||q5?0:208),2);
        if(q4||q5)std::memcpy(parts[3].data()+dst*2,src+2,2);
        std::memcpy(parts[4].data()+row_block*scale_n,src+(q4||q5?4:192),scale_n);
        for(int i=0;i<256;++i){
            const int group=q4||q5?i/64:(i/128)*2+(i/32)%2;
            const int shift=q4||q5?4*((i/32)%2):4*((i/64)%2);
            const unsigned lo=(q[group*32+i%32]>>shift)&15u;
            const size_t index=((size_t(e)*kb+b)*m*32+(i/8)*m+r)*4+(i%8)/2;
            parts[0][index]|=static_cast<unsigned char>(lo<<(4*(i%2)));
            if(q5){
                const unsigned bit=(h[i%32]>>(i/32))&1u;
                const size_t off=((size_t(e)*kb+b)*m*8+(i/32)*m+r)*4+(i%32)/8;
                parts[1][off]|=static_cast<unsigned char>(bit<<(i%8));
            }else if(!q4){
                const unsigned bits=(h[(i/128)*32+i%32]>>(2*((i/32)%4)))&3u;
                const size_t off=((size_t(e)*kb+b)*m*16+(i/16)*m+r)*4+(i%16)/4;
                parts[1][off]|=static_cast<unsigned char>(bits<<(2*(i%4)));
            }
        }
    }
    const char * names[]={"low-quants","high-quants","d","dmin","scales"};
    bool ok=true;
    for(int i=0;i<5;++i)if(!parts[i].empty()){
        std::vector<unsigned char> got(parts[i].size());
        if(!read(w,i,got.data(),got.size())){
            std::printf("Raw SoA %s read failed\n",names[i]);ok=false;continue;
        }
        auto it=std::mismatch(parts[i].begin(),parts[i].end(),got.begin());
        if(it.first!=parts[i].end()){
            std::printf("Raw SoA %s mismatch offset=%zu expected=%u actual=%u\n",names[i],size_t(it.first-parts[i].begin()),unsigned(*it.first),unsigned(*it.second));ok=false;
        }else std::printf("Raw SoA %s exact (%zu bytes)\n",names[i],got.size());
    }
    return ok;
}
inline bool run_case(ggml_backend_t cpu,ggml_backend_t gpu,Upload upload,RawRead read,Refill refill,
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
        const bool raw_ok=raw_layout(&candidate.alias,read,bytes);
        ggml_backend_tensor_get(&candidate.alias,readback.data(),0,readback.size());
        if(readback!=bytes){
            auto it=std::mismatch(bytes.begin(),bytes.end(),readback.begin());
            std::printf("FAIL byte readback offset=%zu\n",size_t(it.first-bytes.begin()));return false;
        }
        if(!raw_ok)return false;
        if(!candidate.execute(input,route,b,gpu_ms))return false;
        double cross=distance(a,b),error=oracle(type,bytes,input,route,b,k,m,experts,top,tokens,channels);
        std::printf("round=%d readback=exact CPU_NMSE=%g GPU_NMSE=%g cross_NMSE=%g cpu_ms=%.3f gpu_ms=%.3f upload_ms=%.3f\n",
                    round,cpu_error,error,cross,cpu_ms,gpu_ms,upload_ms);
        if(!std::isfinite(cross)||!std::isfinite(error)||cross>.005||error>.005){
            // If the physical bytes are correct, isolate scale/min and nibble
            // interpretation with one-hot activations on different subblocks.
            if(type!=GGML_TYPE_Q6_K && tokens==1 && channels==1){
                auto * traits=ggml_get_type_traits(type);
                std::vector<float> basis(input.size(),0),out,row(k);
                const size_t stride=ggml_row_size(type,k);
                for(int i:{0,1,32,127,128,255,256,k-1}){
                    if(i>=k)continue;
                    std::fill(basis.begin(),basis.end(),0);
                    basis[i]=1;
                    double ignored=0;
                    if(!candidate.execute(basis,route,out,ignored))break;
                    double err2=0,ref2=0;
                    for(int j=0;j<top;++j)for(int r=0;r<m;++r){
                        traits->to_float(bytes.data()+(size_t(route[j])*m+r)*stride,row.data(),k);
                        double v=row[i],got=out[size_t(j)*m+r];
                        err2+=(v-got)*(v-got);ref2+=v*v;
                    }
                    traits->to_float(bytes.data()+size_t(route[0])*m*stride,row.data(),k);
                    std::printf("ONE_HOT feature=%d NMSE=%g row0_expected=%g row0_actual=%g\n",i,err2/std::max(ref2,1e-20),row[i],out[0]);
                }
            }
            return false;
        }
    }
    if(gpu && tokens==64) {
        if(!refill)return false;
        const size_t per=candidate.w->nb[2];
        if(refill(candidate.w,-1,bytes.data(),per) ||
           refill(candidate.w,experts,bytes.data(),per) ||
           refill(candidate.w,0,bytes.data(),per-1) ||
           refill(candidate.w,0,nullptr,per)){
            std::puts("FAIL invalid partial refill accepted");return false;
        }
        double timings[3]={};
        int n=0;
        for(int e:{0,experts/2,experts-1}){
            // Replace the target expert using another expert's quantized
            // bytes; all other experts must remain unchanged.
            std::vector<unsigned char> replacement(bytes.begin()+((e+1)%experts)*per,
                                                   bytes.begin()+((e+1)%experts+1)*per);
            auto t=Clock::now();
            if(!refill(candidate.w,e,replacement.data(),per))return false;
            timings[n++]=ms(t);
            if(candidate.w->extra!=candidate.alias.extra)return false;
            std::copy(replacement.begin(),replacement.end(),bytes.begin()+e*per);
        }
        if(!raw_layout(&candidate.alias,read,bytes))return false;
        ggml_backend_tensor_get(&candidate.alias,readback.data(),0,readback.size());
        if(readback!=bytes || !ref.write(bytes))return false;
        double cpu_ms=0,gpu_ms=0;
        if(!ref.execute(input,route,a,cpu_ms)||!candidate.execute(input,route,b,gpu_ms))return false;
        const double cross=distance(a,b),err=oracle(type,bytes,input,route,b,k,m,experts,top,tokens,channels);
        std::sort(timings,timings+3);
        std::printf("PARTIAL refill 3/%d experts bytes_per_expert=%zu median_ms=%.3f min_ms=%.3f max_ms=%.3f cross_NMSE=%g oracle_NMSE=%g\n",
                    experts,per,timings[1],timings[0],timings[2],cross,err);
        if(!std::isfinite(cross)||!std::isfinite(err)||cross>.005||err>.005)return false;
    }
    return true;
}
// Distinct, noncontiguous expert IDs, compact upload, and resident arithmetic.
// Larger synthetic expert counts exercise mapping and router strides; not
// a full model or a measurement of flash streaming.
inline bool batch_case(ggml_backend_t cpu,ggml_backend_t gpu,Upload upload,RawRead read,
                       Refill refill,Batch batch,ggml_type type,int k,int m,int experts,int channels) {
    constexpr int tokens=256,top=8;
    const size_t per=ggml_row_size(type,k)*m;
    std::printf("START BATCH %s K=%d M=%d experts=%d tokens=%d channels=%d\n",
                ggml_type_name(type),k,m,experts,tokens,channels);
    std::vector<unsigned char> bytes(per*experts),readback;
    std::vector<float> row(size_t(k)*m),input(size_t(k)*channels*tokens),a,b;
    std::vector<int32_t> route(size_t(experts)*tokens,-1);
    for(int e=0;e<experts;++e){
        for(size_t i=0;i<row.size();++i)
            row[i]=(int(hash(uint32_t(i)+uint32_t(e)*0x9e3779b9u+0x123456u)%4096)-2048)/2048.f;
        ggml_quantize_chunk(type,row.data(),bytes.data()+size_t(e)*per,0,m,k,nullptr);
    }
    for(size_t i=0;i<input.size();++i)input[i]=(int(hash(uint32_t(i)+777)%4096)-2048)/2048.f;
    for(int t=0;t<tokens;++t)for(int j=0;j<top;++j)route[t*experts+j]=(t*3+j*5)%experts;
    Graph ref(cpu,nullptr),candidate(gpu,upload);
    if(!ref.init(type,k,m,experts,top,tokens,channels,bytes))return false;
    if(gpu&&!candidate.init(type,k,m,experts,top,tokens,channels,bytes))return false;
    if(gpu){
        if(!refill||!batch||!read)return false;
        uint32_t invalid[]={0,uint32_t(experts)},duplicate[]={0,0};
        if(batch(candidate.w,invalid,2,bytes.data(),2*per) ||
           batch(candidate.w,duplicate,2,bytes.data(),2*per) ||
           batch(candidate.w,duplicate,0,bytes.data(),0) ||
           batch(candidate.w,nullptr,1,bytes.data(),per) ||
           batch(candidate.w,duplicate,1,bytes.data(),per-1)){
            std::puts("FAIL invalid indexed batch accepted");return false;
        }
        // Both measured routes write identical data into identical destinations.
        // Alternate the order to reduce warm-up bias; report total API time.
        for(int count: experts==16?std::vector<int>{1,4,8,16}:std::vector<int>{8,32,128,256}){
            std::vector<uint32_t> ids(count);
            std::vector<unsigned char> compact(size_t(count)*per);
            for(int i=0;i<count;++i){
                ids[i]=uint32_t((i*5+experts-1)%experts);
                std::memcpy(compact.data()+size_t(i)*per,bytes.data()+size_t((ids[i]+1)%experts)*per,per);
            }
            double one_ms[2]={},batch_ms[2]={};
            for(int trial=0;trial<2;++trial){
                for(int order=0;order<2;++order){
                    const bool indexed=(trial+order)%2==0;
                    // Reset changed destinations outside the timed interval,
                    // to make both paths write actual changes.
                    std::vector<unsigned char> reset(compact.size());
                    for(int i=0;i<count;++i)
                        std::memcpy(reset.data()+size_t(i)*per,bytes.data()+size_t(ids[i])*per,per);
                    if(!batch(candidate.w,ids.data(),ids.size(),reset.data(),reset.size()))return false;
                    auto t=Clock::now();
                    if(indexed){
                        if(!batch(candidate.w,ids.data(),ids.size(),compact.data(),compact.size()))return false;
                        batch_ms[trial]=ms(t);
                    }else{
                        for(int i=0;i<count;++i)
                            if(!refill(candidate.w,int(ids[i]),compact.data()+size_t(i)*per,per))return false;
                        one_ms[trial]=ms(t);
                    }
                    auto expected=bytes;
                    for(int i=0;i<count;++i)std::memcpy(expected.data()+size_t(ids[i])*per,compact.data()+size_t(i)*per,per);
                    if(!raw_layout(&candidate.alias,read,expected))return false;
                }
            }
            for(int i=0;i<count;++i)std::memcpy(bytes.data()+size_t(ids[i])*per,compact.data()+size_t(i)*per,per);
            if(candidate.w->extra!=candidate.alias.extra || !raw_layout(&candidate.alias,read,bytes))return false;
            std::printf("BATCH refill count=%d/%d bytes=%zu single_mean_ms=%.3f batch_mean_ms=%.3f single_trials=%.3f,%.3f batch_trials=%.3f,%.3f\n",
                        count,experts,compact.size(),(one_ms[0]+one_ms[1])/2,(batch_ms[0]+batch_ms[1])/2,
                        one_ms[0],one_ms[1],batch_ms[0],batch_ms[1]);
        }
        readback.resize(bytes.size());
        ggml_backend_tensor_get(&candidate.alias,readback.data(),0,readback.size());
        if(readback!=bytes)return false;
    }
    if(!ref.write(bytes))return false;
    double cpu_ms=0,gpu_ms=0;
    if(!ref.execute(input,route,a,cpu_ms))return false;
    const double cpu_err=oracle(type,bytes,input,route,a,k,m,experts,top,tokens,channels);
    if(!std::isfinite(cpu_err)||cpu_err>.005)return false;
    if(!gpu){std::printf("BATCH CPU oracle=%g cpu_ms=%.3f\n",cpu_err,cpu_ms);return true;}
    if(!candidate.execute(input,route,b,gpu_ms))return false;
    const double cross=distance(a,b),err=oracle(type,bytes,input,route,b,k,m,experts,top,tokens,channels);
    std::printf("BATCH final readback=exact CPU_NMSE=%g GPU_NMSE=%g cross_NMSE=%g cpu_ms=%.3f gpu_ms=%.3f\n",
                cpu_err,err,cross,cpu_ms,gpu_ms);
    return std::isfinite(cross)&&std::isfinite(err)&&cross<=.005&&err<=.005;
}
inline int batch_suite(ggml_backend_t cpu,ggml_backend_t gpu,Upload upload,RawRead read,Refill refill,Batch batch) {
    auto reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto threads=reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads"));
    if(!threads)return 1;
    threads(cpu,4);
    int pass=0,fail=0;
    auto run=[&](ggml_type type,int k,int m,int experts,int channels){
        if(batch_case(cpu,gpu,upload,read,refill,batch,type,k,m,experts,channels))++pass;else ++fail;
    };
    for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K}){
        run(type,2048,512,16,1);run(type,512,2048,16,8);
    }
    // Model-like expert count; smaller per-expert matrix bounds RAM and duration.
    run(GGML_TYPE_Q4_K,512,512,256,1);
    std::printf("Indexed expert batch %s cases: passed=%d failed=%d\n",gpu?"OpenCL":"CPU oracle control",pass,fail);
    return fail?1:0;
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
inline int suite(ggml_backend_t cpu,ggml_backend_t gpu,Upload upload,RawRead read=nullptr,Refill refill=nullptr) {
    auto reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto threads=reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads"));
    if(!threads)return 1;
    int pass=0,fail=0;
    for(int tokens:{1,32,64}){
        threads(cpu,tokens==1?2:4);
        for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K}){
            for(int down:{0,1}){
                bool ok=run_case(cpu,gpu,upload,read,refill,type,down?512:2048,down?2048:512,tokens,down?8:1);
                if(ok)++pass;else ++fail;
            }
        }
    }
    std::printf("Expert matmul %s cases: passed=%d failed=%d\n",gpu?"OpenCL":"CPU oracle control",pass,fail);
    return fail?1:0;
}
}
