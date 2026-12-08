import pathlib,re,subprocess,tempfile,os
root=pathlib.Path(__file__).resolve().parents[1]
d=root/'third_party/llama.cpp/ggml/src/ggml-opencl/kernels'
source=[]
for mode in ('gemv','gemm'):
 for q in (4,5):
  s=(d/f'{mode}_moe_q{q}_k_f32_ns.cl').read_text()
  f=re.search(r'static inline uint get_scale_min_k4_packed\([^}]+\}',s).group()
  source.append(f.replace('get_scale_min_k4_packed',f'{mode}{q}'))
program=r'''
#include <cstdint>
#include <random>
#include <cstdio>
#include <cstdlib>
using uint=uint32_t; using uchar=uint8_t;
#define global
'''+ '\n'.join(source)+r'''
int main(){
 std::mt19937 rng(730);
 for(int n=0;n<65536;++n){
  uchar q[12]={},s[8],m[8];
  for(int j=0;j<8;++j){s[j]=rng()%64;m[j]=rng()%64;}
  for(int j=0;j<4;++j){
   q[j]=s[j]|((s[j+4]>>4)<<6);
   q[j+4]=m[j]|((m[j+4]>>4)<<6);
   q[j+8]=(s[j+4]&15)|((m[j+4]&15)<<4);
  }
  for(int j=0;j<8;++j){
   uint expected=s[j]|(uint(m[j])<<8);
   if(gemv4(j,q)!=expected||gemv5(j,q)!=expected||gemm4(j,q)!=expected||gemm5(j,q)!=expected)return 1;
  }
 }
 std::puts("PASS 2097152 packed scale/min comparisons");
}
'''
with tempfile.TemporaryDirectory() as tmp:
 p=pathlib.Path(tmp)/'test.cpp';p.write_text(program)
 exe=pathlib.Path(tmp)/'test'
 subprocess.run([os.environ.get('CXX','c++'),'-O2','-std=c++17',str(p),'-o',str(exe)],check=True)
 subprocess.run([str(exe)],check=True)
