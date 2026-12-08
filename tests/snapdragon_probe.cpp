// Bounded, isolated diagnostic: no model, root, driver changes or CPU fallback
// for the NNAPI accelerator test. CPU test uses actual GGML expert matmul.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "opencl_moe_probe.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#if defined(__ANDROID__)
#include <android/NeuralNetworks.h>
#include <sys/auxv.h>
#include <asm/hwcap.h>
#include <dlfcn.h>
#include <sched.h>
#endif
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static uint32_t mix(uint32_t x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}
static bool cpu_case(ggml_backend_t cpu,ggml_type type,int k,int m,int tokens) {
    constexpr int experts=16, top=8;
    auto * c=ggml_init({ggml_tensor_overhead()*8+ggml_graph_overhead(),nullptr,true});
    if(!c) return false;
    auto * w=ggml_new_tensor_3d(c,type,k,m,experts);
    auto * x=ggml_new_tensor_3d(c,GGML_TYPE_F32,k,1,tokens);
    auto * ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,top,tokens);
    auto * y=ggml_mul_mat_id(c,w,x,ids);
    auto * graph=ggml_new_graph(c); ggml_build_forward_expand(graph,y);
    auto * buf=ggml_backend_alloc_ctx_tensors(c,cpu);
    if(!buf) { ggml_free(c);return false; }
    std::vector<unsigned char> quant(ggml_nbytes(w));
    std::vector<float> row(size_t(k)*m), input(size_t(k)*tokens), result(size_t(ggml_nelements(y))), ref;
    for(int e=0;e<experts;++e) {
        for(size_t i=0;i<row.size();++i) row[i]=(int(mix(uint32_t(i)+uint32_t(e)*0x9e3779b9u)%4096)-2048)/2048.f;
        ggml_quantize_chunk(type,row.data(),quant.data()+size_t(e)*w->nb[2],0,m,k,nullptr);
    }
    for(size_t i=0;i<input.size();++i) input[i]=(int(mix(uint32_t(i)+123456u)%4096)-2048)/2048.f;
    std::vector<int32_t> routing(size_t(top)*tokens);
    for(int t=0;t<tokens;++t) for(int j=0;j<top;++j) routing[t*top+j]=(t*3+j*5)%experts;
    ggml_backend_tensor_set(w,quant.data(),0,quant.size());
    ggml_backend_tensor_set(x,input.data(),0,input.size()*sizeof(float));
    ggml_backend_tensor_set(ids,routing.data(),0,routing.size()*sizeof(int32_t));
    auto reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto threads=reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads"));
    bool ok=threads!=nullptr;
    for(int n:{1,2,4,6,8}) {
        if(!ok) break;
        threads(cpu,n);
        if(ggml_backend_graph_compute(cpu,graph)!=GGML_STATUS_SUCCESS) {ok=false;break;}
        ggml_backend_synchronize(cpu);
        ggml_backend_tensor_get(y,result.data(),0,result.size()*sizeof(float));
        if(!std::all_of(result.begin(),result.end(),[](float z){return std::isfinite(z);})) {ok=false;break;}
        if(n==1) ref=result;
        double err=0, norm=0;
        for(size_t i=0;i<result.size();++i) {double d=double(ref[i])-result[i];err+=d*d;norm+=double(ref[i])*ref[i];}
        double ms[3]={};
        for(double & v:ms) {
            auto t=Clock::now();
            if(ggml_backend_graph_compute(cpu,graph)!=GGML_STATUS_SUCCESS) {ok=false;break;}
            ggml_backend_synchronize(cpu);v=elapsed(t);
        }
        ggml_backend_tensor_get(y,result.data(),0,result.size()*sizeof(float));
        double repeat_err=0;
        for(size_t i=0;i<result.size();++i) {
            if(!std::isfinite(result[i])) {ok=false;break;}
            double d=double(ref[i])-result[i];repeat_err+=d*d;
        }
        std::sort(ms,ms+3);
        const double nmse=std::max(err,repeat_err)/std::max(norm,1e-20);
        std::printf("CPU MoE %s K=%d M=%d experts=%d top=%d tokens=%d threads=%d median_ms=%.3f min_ms=%.3f max_ms=%.3f NMSE=%g\n",ggml_type_name(type),k,m,experts,top,tokens,n,ms[1],ms[0],ms[2],nmse);
        if(!std::isfinite(nmse)||nmse>1e-5) ok=false;
    }
    ggml_backend_buffer_free(buf);ggml_free(c);return ok;
}
#if defined(__ANDROID__)
static ggml_backend_reg_t load_cpu(const char * dir) {
    int best=0;std::string path;std::error_code ec;
    for(const auto & e:std::filesystem::directory_iterator(dir,ec)) {
        auto name=e.path().filename().string();
        if(name.rfind("libggml-cpu-android_",0)!=0||e.path().extension()!=".so") continue;
        void * lib=dlopen(e.path().c_str(),RTLD_NOW|RTLD_LOCAL);
        if(!lib) {std::printf("CPU variant %s unavailable\n",name.c_str());continue;}
        auto score=reinterpret_cast<int(*)()>(dlsym(lib,"ggml_backend_score"));
        int s=score?score():0;
        std::printf("CPU variant %s score=%d\n",name.c_str(),s);
        dlclose(lib);
        if(s>best) {best=s;path=e.path().string();}
    }
    std::printf("Selected CPU variant: %s score=%d\n",path.c_str(),best);
    return best?ggml_backend_load(path.c_str()):nullptr;
}
static void report_cpu() {
    auto hw=getauxval(AT_HWCAP), hw2=getauxval(AT_HWCAP2);
    std::printf("HWCAP=%lx HWCAP2=%lx dotprod=%d fp16=%d i8mm=%d sve=%d sve2=%d\n",hw,hw2,!!(hw&HWCAP_ASIMDDP),!!(hw&HWCAP_ASIMDHP),!!(hw2&HWCAP2_I8MM),!!(hw&HWCAP_SVE),!!(hw2&HWCAP2_SVE2));
    cpu_set_t affinity;CPU_ZERO(&affinity);
    if(sched_getaffinity(0,sizeof(affinity),&affinity)==0) {
        for(int i=0;i<CPU_SETSIZE;++i) if(CPU_ISSET(i,&affinity)) {
            std::ifstream maxf("/sys/devices/system/cpu/cpu"+std::to_string(i)+"/cpufreq/cpuinfo_max_freq");
            long long freq=0;maxf>>freq;
            std::printf("allowed CPU %d max_kHz=%lld (0=unreadable)\n",i,freq);
        }
    }
    void * rpc=dlopen("libcdsprpc.so",RTLD_NOW|RTLD_LOCAL);
    if(rpc) {
        for(auto * sym:{"remote_handle_control","remote_handle64_open","rpcmem_alloc","dspqueue_create","dspqueue_export","dspqueue_read","dspqueue_write"})
            std::printf("FastRPC symbol %s: %s\n",sym,dlsym(rpc,sym)?"present":"missing");
        dlclose(rpc);
    } else std::printf("FastRPC library unavailable: %s\n",dlerror());
}
// NNAPI device-specific quant8 fully-connected smoke test. A passing accelerator
// proves this particular driver/operation, not a GGUF or Hexagon backend.
static int nn_case(ANeuralNetworksDevice * dev,int width) {
    constexpr int k=256,m=256;
    ANeuralNetworksModel * model=nullptr;
    ANeuralNetworksCompilation * comp=nullptr;
    ANeuralNetworksExecution * exec=nullptr;
    int rc=ANeuralNetworksModel_create(&model);
    if(rc) return rc;
    uint32_t xd[]={uint32_t(width),k},wd[]={m,k},bd[]={m},yd[]={uint32_t(width),m};
    const ANeuralNetworksOperandType types[]={
        {ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,xd,1.f/16,128},
        {ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,wd,1.f/16,128},
        {ANEURALNETWORKS_TENSOR_INT32,1,bd,1.f/256,0},
        {ANEURALNETWORKS_INT32,0,nullptr,0,0},
        {ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,yd,1.f/16,128}};
    std::vector<uint8_t> x(size_t(width)*k),w(size_t(m)*k),y(size_t(width)*m);
    std::vector<int32_t> bias(m,0);
    for(size_t i=0;i<x.size();++i)x[i]=uint8_t(121+mix(uint32_t(i)+333)%15);
    for(size_t i=0;i<w.size();++i)w[i]=uint8_t(121+mix(uint32_t(i)+777)%15);
    int32_t act=ANEURALNETWORKS_FUSED_NONE;
    uint32_t ins[]={0,1,2,3},outs[]={4},inputs[]={0};
    const ANeuralNetworksDevice * devices[]={dev};
    bool supported=false;double ms[3]={};int maxerr=0;
    auto check=[&](int r){if(!rc)rc=r;return !rc;};
    for(const auto & type:types) {if(!check(ANeuralNetworksModel_addOperand(model,&type)))break;}
    if(!rc)check(ANeuralNetworksModel_setOperandValue(model,1,w.data(),w.size()));
    if(!rc)check(ANeuralNetworksModel_setOperandValue(model,2,bias.data(),bias.size()*sizeof(int32_t)));
    if(!rc)check(ANeuralNetworksModel_setOperandValue(model,3,&act,sizeof(act)));
    if(!rc)check(ANeuralNetworksModel_addOperation(model,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs));
    if(!rc)check(ANeuralNetworksModel_identifyInputsAndOutputs(model,1,inputs,1,outs));
    if(!rc)check(ANeuralNetworksModel_finish(model));
    if(!rc)check(ANeuralNetworksModel_getSupportedOperationsForDevices(model,devices,1,&supported));
    if(!rc&&!supported) rc=77;
    if(!rc)check(ANeuralNetworksCompilation_createForDevices(model,devices,1,&comp));
    if(!rc)check(ANeuralNetworksCompilation_finish(comp));
    for(int r=-1;r<3&&!rc;++r) {
        check(ANeuralNetworksExecution_create(comp,&exec));
        if(!rc)check(ANeuralNetworksExecution_setInput(exec,0,nullptr,x.data(),x.size()));
        if(!rc)check(ANeuralNetworksExecution_setOutput(exec,0,nullptr,y.data(),y.size()));
        auto t=Clock::now();
        if(!rc)check(ANeuralNetworksExecution_compute(exec));
        if(r>=0)ms[r]=elapsed(t);
        if(exec){ANeuralNetworksExecution_free(exec);exec=nullptr;}
        if(rc)break;
        for(int j=0;j<width;++j)for(int i=0;i<m;++i) {
            int sum=0;for(int l=0;l<k;++l)sum+=(int(x[j*k+l])-128)*(int(w[i*k+l])-128);
            int expected=std::clamp(int(std::lround(sum/16.0))+128,0,255);
            maxerr=std::max(maxerr,std::abs(int(y[j*m+i])-expected));
        }
    }
    if(!rc&&maxerr>1)rc=1;
    std::sort(ms,ms+3);
    std::printf("NNAPI quant8 FC width=%d supported=%d rc=%d max_LSB_error=%d median_ms=%.3f min_ms=%.3f max_ms=%.3f\n",width,int(supported),rc,maxerr,ms[1],ms[0],ms[2]);
    if(comp)ANeuralNetworksCompilation_free(comp);
    ANeuralNetworksModel_free(model);return rc;
}
static int report_nnapi() {
    uint32_t count=0;int rc=ANeuralNetworks_getDeviceCount(&count);
    std::printf("NNAPI enumeration rc=%d devices=%u\n",rc,count);
    if(rc)return 77;
    int pass=0,fail=0;
    for(uint32_t i=0;i<count;++i) {
        ANeuralNetworksDevice * dev=nullptr;
        if(ANeuralNetworks_getDevice(i,&dev))continue;
        const char * name=nullptr,*version=nullptr;int32_t type=0;int64_t level=0;
        ANeuralNetworksDevice_getName(dev,&name);ANeuralNetworksDevice_getVersion(dev,&version);
        ANeuralNetworksDevice_getType(dev,&type);ANeuralNetworksDevice_getFeatureLevel(dev,&level);
        std::printf("NNAPI device %u name=%s version=%s type=%d feature=%lld\n",i,name?name:"?",version?version:"?",type,(long long)level);
        if(type!=ANEURALNETWORKS_DEVICE_ACCELERATOR)continue;
        for(int width:{1,32}) {int r=nn_case(dev,width);if(!r)++pass;else if(r!=77)++fail;}
    }
    std::printf("NNAPI accelerator tests passed=%d failed=%d (not proof of GGUF support)\n",pass,fail);
    return fail?1:pass?0:77;
}
#endif
int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IONBF,0);
#if defined(__ANDROID__)
    if(argc!=3)return 2;
    if(std::strcmp(argv[1],"--npu")==0){report_cpu();return report_nnapi();}
    bool gpu_batch=std::strcmp(argv[1],"--gpu-moe-batch")==0;
    bool gpu_moe=gpu_batch||std::strcmp(argv[1],"--gpu-moe")==0;
    if(!gpu_moe && std::strcmp(argv[1],"--cpu")!=0)return 2;
    report_cpu();
    if(!load_cpu(argv[2]))return 1;
#else
    bool gpu_moe=false;ggml_backend_load_all();
#endif
    auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto cpu=dev?ggml_backend_dev_init(dev,nullptr):nullptr;
    if(!cpu)return 1;
#if defined(__ANDROID__)
    if(gpu_moe) {
        unsetenv("BMOE_S22_MOE_DIAGNOSTIC");
        setenv("GGML_OPENCL_MOE_GEMV_MAX_TOK","1",1);
        setenv("GGML_OPENCL_MOE_DECODE_WIMG","0",1);
        auto reg=ggml_backend_load((std::string(argv[2])+"/libggml-opencl.so").c_str());
        if(!reg || !ggml_backend_reg_dev_count(reg)) { ggml_backend_free(cpu);return 77; }
        auto gpu_dev=ggml_backend_reg_dev_get(reg,0);
        const bool before=moe_probe::supports_named(gpu_dev,"as.bmoe.s22.moe.diagnostic");
        setenv("BMOE_S22_MOE_DIAGNOSTIC","1",1);
        const bool experimental=moe_probe::supports_named(gpu_dev,"as.bmoe.s22.moe.diagnostic");
        const bool normal=moe_probe::supports_named(gpu_dev,"blk.0.ffn_up_exps.weight");
        std::printf("Expert support gate: default=%d diagnostic=%d normal_model=%d\n",before,experimental,normal);
        if(before||normal||!experimental){
            std::puts("SKIP: device does not have the targeted isolated expert path");
            ggml_backend_free(cpu);return 77;
        }
        auto gpu=ggml_backend_dev_init(gpu_dev,nullptr);
        auto upload=reinterpret_cast<moe_probe::Upload>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_opencl_stream_upload"));
        auto read=reinterpret_cast<moe_probe::RawRead>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_opencl_moe_probe_read"));
        auto refill=reinterpret_cast<moe_probe::Refill>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_opencl_moe_probe_refill"));
        if(!gpu||!upload||!read||!refill){if(gpu)ggml_backend_free(gpu);ggml_backend_free(cpu);return 77;}
        auto batch=reinterpret_cast<moe_probe::Batch>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_opencl_moe_probe_batch"));
        int rc=gpu_batch?(batch?moe_probe::batch_suite(cpu,gpu,upload,read,refill,batch):77):moe_probe::suite(cpu,gpu,upload,read,refill);
        ggml_backend_free(gpu);ggml_backend_free(cpu);return rc;
    }
#else
    if(argc==2&&std::strcmp(argv[1],"--moe-oracle")==0){
        int rc=moe_probe::suite(cpu,nullptr,nullptr);ggml_backend_free(cpu);return rc;
    }
    if(argc==2&&std::strcmp(argv[1],"--moe-batch-oracle")==0){
        int rc=moe_probe::batch_suite(cpu,nullptr,nullptr,nullptr,nullptr,nullptr);ggml_backend_free(cpu);return rc;
    }
    (void)gpu_moe;
#endif
    bool ok=true;
    for(int tokens:{1,64}) {
        ok=cpu_case(cpu,GGML_TYPE_Q4_K,2048,512,tokens)&&ok;
        ok=cpu_case(cpu,GGML_TYPE_Q6_K,512,2048,tokens)&&ok;
    }
    ggml_backend_free(cpu);return ok?0:1;
}
