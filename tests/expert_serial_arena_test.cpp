#include "device_arena.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace bmoe;
static void check(bool x,const char * msg){if(!x){std::fprintf(stderr,"FAIL %s\n",msg);std::exit(1);}}
namespace bmoe {
// Only the test calls the private common initializer with a CPU buffer
// stand-in. The production initializer still requires the actual OpenCL seam.
struct DeviceExpertArenaTestAccess {
    static bool init(DeviceExpertArena & a,ggml_backend_dev_t dev,const std::vector<std::string> & paths,
                     const std::vector<LayerExperts> & layers,std::string & err) {
        a.serial_experts_=true;a.serial_dense_=true;
        a.expert_supports_=[](ggml_backend_dev_t,const ggml_tensor *){return true;};
        a.expert_prepare_=[](ggml_tensor * t,const void * bytes,size_t n){
            ggml_backend_tensor_set(t,bytes,0,n);return true;
        };
        a.expert_batch_=[](ggml_tensor * t,const uint32_t * ids,size_t count,const void * data,size_t size){
            if(size!=count*t->nb[2])return false;
            for(size_t i=0;i<count;++i)ggml_backend_tensor_set(t,(const char *)data+i*t->nb[2],ids[i]*t->nb[2],t->nb[2]);
            return true;
        };
        return a.init_slots(dev,paths,layers,1,false,1,true,err);
    }
};
}
int main(){
    ggml_backend_load_all();
    auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(dev!=nullptr,"CPU backend");
    auto cpu=ggml_backend_dev_init(dev,nullptr);check(cpu!=nullptr,"CPU init");
    auto * wc=ggml_init({ggml_tensor_overhead()*12,nullptr,true});
    auto * gc=ggml_init({ggml_tensor_overhead()*20+ggml_graph_overhead()*4,nullptr,true});
    check(wc&&gc,"contexts");
    constexpr int K=256,M=64,E=16,L=2,P=2;
    std::vector<LayerExperts> layers(L);
    std::vector<std::vector<unsigned char>> bytes;
    uint64_t off=0;
    auto path=std::filesystem::temp_directory_path()/("bmoe-serial-arena-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".bin");
    {
        std::ofstream file(path,std::ios::binary);
        check(bool(file),"temporary source");
        for(int l=0;l<L;++l){
            layers[l].bound=true;
            for(int p=0;p<P;++p){
                // Exercise different quantization variants sharing the slot.
                auto * w=ggml_new_tensor_3d(wc,l==0?GGML_TYPE_Q4_K:GGML_TYPE_Q5_K,K,M,E);
                ggml_format_name(w,"blk.%d.ffn_%s_exps.weight",l,p?"down":"up");
                layers[l].proj[p]={w,off,w->nb[2],0};
                bytes.emplace_back(ggml_nbytes(w));
                std::vector<float> f(size_t(K)*M);
                for(int e=0;e<E;++e){
                    for(size_t i=0;i<f.size();++i)f[i]=float(int((i*17+e*7+l*23+p*13)%127)-63)/63.f;
                    ggml_quantize_chunk(w->type,f.data(),bytes.back().data()+size_t(e)*w->nb[2],0,M,K,nullptr);
                }
                file.write((const char *)bytes.back().data(),bytes.back().size());
                off+=bytes.back().size();
            }
        }
        check(bool(file),"source written");
    }
    auto wb=ggml_backend_alloc_ctx_tensors(wc,cpu);check(wb!=nullptr,"original weights");
    auto * x=ggml_new_tensor_3d(gc,GGML_TYPE_F32,K,1,2);
    auto * ids=ggml_new_tensor_2d(gc,GGML_TYPE_I32,E,2);
    auto * topk=ggml_view_2d(gc,ids,2,2,ids->nb[1],0);
    ggml_tensor * out[L][P]={};
    ggml_cgraph * graphs[L][P]={};
    for(int l=0;l<L;++l)for(int p=0;p<P;++p){
        out[l][p]=ggml_mul_mat_id(gc,layers[l].proj[p].tensor,x,topk);
        graphs[l][p]=ggml_new_graph(gc);
        ggml_build_forward_expand(graphs[l][p],out[l][p]);
    }
    auto gb=ggml_backend_alloc_ctx_tensors(gc,cpu);check(gb!=nullptr,"graphs");
    std::vector<float> input(K*2,0.125f);
    ggml_backend_tensor_set(x,input.data(),0,input.size()*sizeof(float));
    std::vector<int32_t> route(E*2,-1);
    route[0]=0;route[1]=5;route[E]=7;route[E+1]=15;
    ggml_backend_tensor_set(ids,route.data(),0,route.size()*sizeof(int32_t));
    std::vector<std::vector<float>> expected;
    void * orig[L][P]={};
    for(int l=0;l<L;++l)for(int p=0;p<P;++p){
        auto * w=layers[l].proj[p].tensor;orig[l][p]=w->data;
        ggml_backend_tensor_set(w,bytes[l*P+p].data(),0,bytes[l*P+p].size());
        check(ggml_backend_graph_compute(cpu,graphs[l][p])==GGML_STATUS_SUCCESS,"CPU baseline");
        expected.emplace_back(ggml_nelements(out[l][p]));
        ggml_backend_tensor_get(out[l][p],expected.back().data(),0,expected.back().size()*sizeof(float));
    }
    {
        DeviceExpertArena arena;
        std::string err;
        check(DeviceExpertArenaTestAccess::init(arena,dev,{path.string()},layers,err),err.c_str());
        arena.set_routed(true,0.85f);
        check(arena.acquire(err),err.c_str());
        arena.place(true);arena.begin_graph();
        for(int l=0;l<L;++l){
            arena.barrier(l,topk);
            check(!arena.failed(),"routed fill");
            for(int p=0;p<P;++p){
                check(ggml_backend_graph_compute(cpu,graphs[l][p])==GGML_STATUS_SUCCESS,"slot compute");
                check(arena.check_expert_matmul(out[l][p],l),"prepared projection");
                std::vector<float> got(expected[l*P+p].size());
                ggml_backend_tensor_get(out[l][p],got.data(),0,got.size()*sizeof(float));
                check(got==expected[l*P+p],"slot output equals original weight");
            }
        }
        arena.end_graph();check(!arena.failed(),"all layers/projections seen");
        check(arena.read_bytes()==4*(layers[0].proj[0].nb2+layers[0].proj[1].nb2+layers[1].proj[0].nb2+layers[1].proj[1].nb2),"only routed experts read");
        check(arena.expert_read_calls()==16,"four sparse reads per projection");
        check(arena.expert_upload_calls()==4,"one upload per projection");
        // Dense routing: four contiguous experts per projection, coalesced.
        route[0]=0;route[1]=1;route[E]=2;route[E+1]=3;
        ggml_backend_tensor_set(ids,route.data(),0,route.size()*sizeof(int32_t));
        arena.begin_graph();
        for(int l=0;l<L;++l){
            arena.barrier(l,topk);
            check(!arena.failed(),"contiguous fill");
            for(int p=0;p<P;++p){
                check(arena.check_expert_matmul(out[l][p],l),"contiguous projection");
                auto * w=layers[l].proj[p].tensor;
                std::vector<unsigned char> got(4*w->nb[2]);
                ggml_backend_tensor_get(w,got.data(),0,got.size());
                check(std::equal(got.begin(),got.end(),bytes[l*P+p].begin()),"contiguous bytes exact");
            }
        }
        arena.end_graph();check(!arena.failed(),"contiguous graph complete");
        check(arena.expert_read_calls()==20,"four contiguous reads coalesced to one per projection");
        check(arena.expert_upload_calls()==8,"second graph upload count");
        // New graph: a stale layer identity is rejected even though the
        // physical allocation is reused, then invalid routing is rejected.
        arena.begin_graph();arena.barrier(1,topk);
        check(!arena.check_expert_matmul(out[0][0],0)&&arena.failed(),"stale layer rejected");
        arena.end_graph();
        arena.begin_graph();route[0]=E;
        ggml_backend_tensor_set(ids,route.data(),0,route.size()*sizeof(int32_t));
        arena.barrier(0,topk);check(arena.failed(),"invalid route rejected");arena.end_graph();
        arena.place(false);
        for(int l=0;l<L;++l)for(int p=0;p<P;++p){
            auto * w=layers[l].proj[p].tensor;
            check(w->data==orig[l][p]&&w->buffer==wb,"original weights restored");
        }
        arena.release();check(!arena.slots_held(),"slot released");
    }
    ggml_backend_buffer_free(gb);ggml_backend_buffer_free(wb);
    ggml_free(gc);ggml_free(wc);ggml_backend_free(cpu);
    std::filesystem::remove(path);
    std::puts("PASS real arena: routed file reads, mixed quant variants, original graph results, stale layer/invalid route rejection, restore/release");
}
