#!/usr/bin/env python3
"""Execute the actual six scalar OpenCL kernels as host C++ with simulated IDs.
Independent byte-layout oracle; not a driver or OpenCL runtime test.
"""
import os
import pathlib
import re
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
src = (root / "third_party/llama.cpp/ggml/src/ggml-opencl/kernels/cvt.cl").read_text()

def body(name, prefix):
    a = src.index(prefix + name + "(")
    start = src.index("{", a)
    depth = 1
    i = start + 1
    while depth:
        depth += (src[i] == "{") - (src[i] == "}")
        i += 1
    return src[a:i]

preamble = r"""
#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <cstdlib>
#include <type_traits>
using uchar=uint8_t; using uint=uint32_t; using half=uint16_t;
#define __global
#define kernel
#define QK_K 256
#define K_SCALE_SIZE 12
static uint ids[3], offsets[3];
static uint get_global_id(uint n){return ids[n];}
static uint get_global_offset(uint n){return offsets[n];}
"""
blocks = "\n".join(re.search(r"struct block_q" + k + r"_K\s*\{[^}]+\};", src).group() for k in ("4", "5", "6"))
kernels = "\n".join([body("trans4_pack_word", "static inline uint "), body("trans4_restore_word", "static inline void ")] +
    [body("kernel_" + op + "_block_q" + k + "_k_trans4_ns", "kernel void ") for k in ("4","5","6") for op in ("convert","restore")])
for q in ("4","5","6"):
    name="kernel_convert_block_q"+q+"_k_trans4_ns"
    original=body(name,"kernel void ")
    indexed=body(name+"_indexed","kernel void ")
    expected=original.replace(name+"(",name+"_indexed(",1).replace(
        "uchar mask_F0\n)","uchar mask_F0,\n    __global const uint * expert_ids\n)",1).replace(
        "uint i02 = get_global_id(2);","uint src_expert = get_global_id(2);\n    uint i02 = expert_ids[src_expert];",1).replace(
        "(i02 - get_global_offset(2))","src_expert",1)
    assert indexed==expected, "indexed and full repackers must not drift"
    kernels+="\n"+indexed
# Exercise the exact new device-readback oracle with the simulated kernel's
# physical component buffers, including a deliberate single-byte corruption.
probe=(root/"tests/opencl_moe_probe.h").read_text()
raw=probe[probe.index("inline bool raw_layout("):probe.index("inline bool run_case(")]
raw_preamble=r"""
enum ggml_type {GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K};
struct ggml_tensor {int64_t ne[4];ggml_type type;};
using RawRead=bool(*)(const ggml_tensor*,int,void*,size_t);
static const void * raw_parts[5];
static size_t raw_sizes[5];
static bool read_component(const ggml_tensor*,int i,void *out,size_t n){
    if(i<0||i>=5||n!=raw_sizes[i])return false;
    std::memcpy(out,raw_parts[i],n);return true;
}
"""
harness = r"""
static void require(bool x){if(!x){std::fprintf(stderr,"FAIL repack layout/roundtrip\n");std::exit(1);}}
static std::mt19937 rng(730);
template<class B> void fixture(int k,int rows,int experts){
    constexpr bool q4=std::is_same_v<B,block_q4_K>;
    constexpr bool q5=std::is_same_v<B,block_q5_K>;
    constexpr int scales=q4||q5?12:16;
    constexpr int high=q4?0:q5?8:16;
    int kb=k/256,n=kb*rows*experts;
    std::vector<B> a(n),out(n);
    for(auto & b:a){
        auto p=reinterpret_cast<unsigned char*>(&b);
        for(size_t i=0;i<sizeof(B);++i)p[i]=uint8_t(rng());
        b.d &= 0x7bff;
        if constexpr(q4||q5)b.dm &= 0x7bff;
    }
    std::vector<uint> q(n*32,0xdeadbeef),h(n*high,0xdeadbeef);
    std::vector<half>d(n),dm(n);
    std::vector<uchar>s(n*scales);
    auto visit=[&](auto fun){
        for(ids[2]=0;ids[2]<uint(experts);++ids[2])
        for(ids[1]=0;ids[1]<uint(kb);++ids[1])
        for(ids[0]=0;ids[0]<uint(rows+3);++ids[0])fun();
    };
    visit([&]{
        if constexpr(q4)kernel_convert_block_q4_k_trans4_ns(a.data(),q.data(),d.data(),dm.data(),s.data(),k,rows,15,240);
        else if constexpr(q5)kernel_convert_block_q5_k_trans4_ns(a.data(),q.data(),h.data(),d.data(),dm.data(),s.data(),k,rows,15,240);
        else kernel_convert_block_q6_k_trans4_ns(a.data(),q.data(),h.data(),d.data(),reinterpret_cast<char*>(s.data()),k,rows,15,240);
    });
    for(int e=0;e<experts;++e)for(int r=0;r<rows;++r)for(int b=0;b<kb;++b){
        auto & x=a[(e*rows+r)*kb+b];
        int base=(e*kb+b)*rows+r;
        require(d[base]==x.d);
        if constexpr(q4||q5)require(dm[base]==x.dm);
        const uchar * raw;
        const uchar * sc;
        if constexpr(q4){raw=x.q;sc=x.s;}
        else if constexpr(q5){raw=x.qs;sc=x.s;}
        else {raw=x.ql;sc=reinterpret_cast<const uchar*>(x.scales);}
        require(std::memcmp(s.data()+((e*rows+r)*kb+b)*scales,sc,scales)==0);
        // Independently enumerate destination bytes; compare the exact layout
        // consumed by the existing matmul kernels, not just an inverse pair.
        for(int j=0;j<128;++j){
            int segment=j/16, ix=j%16;
            int group=q4||q5?segment/2:((segment/4)*2+segment%2);
            bool hi=q4||q5?segment%2:segment%4>=2;
            uchar x0=raw[group*32+2*ix],x1=raw[group*32+2*ix+1];
            uchar expected=hi?(x0/16+(x1/16)*16):(x0%16+(x1%16)*16);
            uint word=q[(e*kb+b)*rows*32+(j/4)*rows+r];
            require(uchar(word>>(8*(j%4)))==expected);
        }
        if constexpr(q5){
            for(int bit=0;bit<8;++bit){
                uint expected=0;
                for(int z=0;z<32;++z)expected|=uint((x.qh[z]>>bit)&1)<<z;
                require(h[(e*kb+b)*rows*8+bit*rows+r]==expected);
            }
        }else if constexpr(!q4){
            for(int j=0;j<16;++j){
                uint expected=0;
                for(int z=0;z<16;++z){
                    int offset=j/8*32+j%2*16+z;
                    expected|=uint((x.qh[offset]>>(2*((j/2)%4)))&3)<<(2*z);
                }
                require(h[(e*kb+b)*rows*16+j*rows+r]==expected);
            }
        }
    }
    ggml_tensor tensor{{k,rows,experts,1},q4?GGML_TYPE_Q4_K:q5?GGML_TYPE_Q5_K:GGML_TYPE_Q6_K};
    const auto * bytes=reinterpret_cast<const uchar*>(a.data());
    std::vector<uchar> encoded(bytes,bytes+n*sizeof(B));
    raw_parts[0]=q.data();raw_sizes[0]=q.size()*sizeof(uint);
    raw_parts[1]=h.data();raw_sizes[1]=h.size()*sizeof(uint);
    raw_parts[2]=d.data();raw_sizes[2]=d.size()*sizeof(half);
    raw_parts[3]=dm.data();raw_sizes[3]=dm.size()*sizeof(half);
    raw_parts[4]=s.data();raw_sizes[4]=s.size();
    require(raw_layout(&tensor,read_component,encoded));
    if(k==256&&rows==1&&experts==1){
        q[0]^=1;require(!raw_layout(&tensor,read_component,encoded));q[0]^=1;
    }
    visit([&]{
        if constexpr(q4)kernel_restore_block_q4_k_trans4_ns(q.data(),d.data(),dm.data(),s.data(),out.data(),k,rows,15,240);
        else if constexpr(q5)kernel_restore_block_q5_k_trans4_ns(q.data(),h.data(),d.data(),dm.data(),s.data(),out.data(),k,rows,15,240);
        else kernel_restore_block_q6_k_trans4_ns(q.data(),h.data(),d.data(),reinterpret_cast<char*>(s.data()),out.data(),k,rows,15,240);
    });
    require(std::memcmp(a.data(),out.data(),n*sizeof(B))==0);
    // Same conversion kernels, but the input contains only one expert.
    // Nonzero global offset picks a destination without changing source
    // indices. Recheck every plane and all untouched neighbors.
    if(experts>1){
        const size_t per=size_t(kb)*rows;
        for(int e:{0,experts/2,experts-1}){
            std::vector<B> replacement(a.begin()+((e+1)%experts)*per,a.begin()+((e+1)%experts+1)*per);
            offsets[2]=ids[2]=uint(e);
            for(ids[1]=0;ids[1]<uint(kb);++ids[1])
                for(ids[0]=0;ids[0]<uint(rows+3);++ids[0]){
                    if constexpr(q4)kernel_convert_block_q4_k_trans4_ns(replacement.data(),q.data(),d.data(),dm.data(),s.data(),k,rows,15,240);
                    else if constexpr(q5)kernel_convert_block_q5_k_trans4_ns(replacement.data(),q.data(),h.data(),d.data(),dm.data(),s.data(),k,rows,15,240);
                    else kernel_convert_block_q6_k_trans4_ns(replacement.data(),q.data(),h.data(),d.data(),reinterpret_cast<char*>(s.data()),k,rows,15,240);
                }
            offsets[2]=0;
            std::copy(replacement.begin(),replacement.end(),a.begin()+e*per);
            std::memcpy(encoded.data(),a.data(),encoded.size());
            require(raw_layout(&tensor,read_component,encoded));
        }
        // Two sparse, out-of-order destination IDs, then every ID reversed.
        for(const auto & map:std::vector<std::vector<uint>>{{2,0},{2,1,0}}){
            std::vector<B> replacement(map.size()*per);
            for(size_t i=0;i<map.size();++i)
                std::copy_n(a.begin()+((map[i]+1)%experts)*per,per,replacement.begin()+i*per);
            for(ids[2]=0;ids[2]<map.size();++ids[2])
                for(ids[1]=0;ids[1]<uint(kb);++ids[1])
                    for(ids[0]=0;ids[0]<uint(rows+3);++ids[0]){
                        if constexpr(q4)kernel_convert_block_q4_k_trans4_ns_indexed(replacement.data(),q.data(),d.data(),dm.data(),s.data(),k,rows,15,240,map.data());
                        else if constexpr(q5)kernel_convert_block_q5_k_trans4_ns_indexed(replacement.data(),q.data(),h.data(),d.data(),dm.data(),s.data(),k,rows,15,240,map.data());
                        else kernel_convert_block_q6_k_trans4_ns_indexed(replacement.data(),q.data(),h.data(),d.data(),reinterpret_cast<char*>(s.data()),k,rows,15,240,map.data());
                    }
            for(size_t i=0;i<map.size();++i)
                std::copy_n(replacement.begin()+i*per,per,a.begin()+map[i]*per);
            std::memcpy(encoded.data(),a.data(),encoded.size());
            require(raw_layout(&tensor,read_component,encoded));
        }
        visit([&]{
            if constexpr(q4)kernel_restore_block_q4_k_trans4_ns(q.data(),d.data(),dm.data(),s.data(),out.data(),k,rows,15,240);
            else if constexpr(q5)kernel_restore_block_q5_k_trans4_ns(q.data(),h.data(),d.data(),dm.data(),s.data(),out.data(),k,rows,15,240);
            else kernel_restore_block_q6_k_trans4_ns(q.data(),h.data(),d.data(),reinterpret_cast<char*>(s.data()),out.data(),k,rows,15,240);
        });
        require(std::memcmp(a.data(),out.data(),n*sizeof(B))==0);
    }
}
int main(){
    static_assert(sizeof(block_q4_K)==144 && sizeof(block_q5_K)==176 && sizeof(block_q6_K)==210);
    int cases=0,blocks=0;
    for(int k:{256,512,2048})for(int r:{1,32,65})for(int e:{1,3}){
        fixture<block_q4_K>(k,r,e);fixture<block_q5_K>(k,r,e);fixture<block_q6_K>(k,r,e);
        cases+=3;blocks+=3*(k/256)*r*e;
    }
    std::printf("PASS %d cases / %d blocks: independent layout and byte-exact restore\n",cases,blocks);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    cpp=pathlib.Path(tmp)/"repack.cpp"
    exe=pathlib.Path(tmp)/"repack"
    cpp.write_text(preamble+blocks+"\n"+kernels+"\n"+raw_preamble+raw+harness)
    subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-O2", "-Wall", "-Wextra", "-Wno-unknown-pragmas", str(cpp),"-o",str(exe)],check=True)
    result=subprocess.run([str(exe)],check=True,capture_output=True,text=True)
    print(result.stdout.splitlines()[-1])
    assert result.stdout.count("Raw SoA low-quants mismatch")==3
    print("PASS raw device layout oracle (54 fixtures, 3 injected errors, 81 single-expert replacements, 54 indexed batches)")
