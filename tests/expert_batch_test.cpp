#include "expert_batch.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using bmoe::detail::expert_batches;
static void check(bool x){if(!x){std::fputs("expert_batch test failed\n",stderr);std::exit(1);}}
int main(){
    constexpr size_t n=256,per=23;
    std::vector<uint8_t> scratch,wanted(n),seen;
    for(size_t i=0;i<n;++i)wanted[i]=(i%3==0||i==255);
    int reads=0,writes=0;
    auto read=[&](uint32_t e,void * p,size_t bytes){++reads;std::memset(p,int(e),bytes);return true;};
    auto upload=[&](const uint32_t * ids,size_t count,const void * p,size_t bytes){
        ++writes;check(count<=7&&bytes==count*per);
        auto b=(const uint8_t*)p;
        for(size_t i=0;i<count;++i){
            for(size_t j=0;j<per;++j)check(b[i*per+j]==ids[i]);
            seen.push_back(uint8_t(ids[i]));
        }
        return true;
    };
    check(expert_batches(n,per,wanted,per*7+2,32,scratch,read,upload));
    check(reads==86&&writes==13&&seen.size()==86);
    for(size_t i=0,j=0;i<n;++i)if(wanted[i])check(seen[j++]==i);
    check(scratch.size()==per*7);
    reads=writes=0;seen.clear();
    check(expert_batches(n,per,{},per*7+2,32,scratch,read,upload));
    check(reads==256&&writes==37&&seen.size()==256);
    for(size_t i=0;i<n;++i)check(seen[i]==i);
    reads=writes=0;seen.clear();
    auto fail_read=[&](uint32_t e,void *p,size_t bytes){if(e==10)return false;return read(e,p,bytes);};
    check(!expert_batches(n,per,{},per*7,32,scratch,fail_read,upload));
    check(reads==10&&writes==1&&seen.size()==7);
    writes=0;
    auto fail_upload=[&](const uint32_t *,size_t,const void *,size_t){++writes;return false;};
    check(!expert_batches(n,per,{},per*7,32,scratch,read,fail_upload));
    check(writes==1);
    check(!expert_batches(n,per,{},per-1,32,scratch,read,upload));
    check(!expert_batches(n,per,{1,0},per*7,32,scratch,read,upload));
    check(!expert_batches(n,per,{},per*7,0,scratch,read,upload));
    check(!expert_batches(0,per,{},per*7,32,scratch,read,upload));
    check(!expert_batches(n,0,{},per*7,32,scratch,read,upload));
    writes=reads=0;
    check(expert_batches(n,per,std::vector<uint8_t>(n,0),per*7,32,scratch,read,upload));
    check(writes==0&&reads==0);
    std::puts("PASS bounded sparse/full gathering, ordered payloads, read/upload failure, malformed input");
}
