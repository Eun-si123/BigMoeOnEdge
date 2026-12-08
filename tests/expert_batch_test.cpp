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
    // Sparse IDs, one cache hit splitting contiguous file runs, and a
    // cap splitting a longer run. Check every payload byte, not just counts.
    {
        const uint32_t ids[]={0,1,2,3,4,8,9,10,11};
        std::vector<uint8_t> buf(sizeof(ids)/sizeof(ids[0])*per),hit(per,2);
        std::vector<uint32_t> starts;
        std::vector<size_t> sizes;
        auto lookup=[&](uint32_t e)->const void * {return e==2?hit.data():nullptr;};
        auto read_run=[&](uint32_t e,void *dst,size_t bytes){
            starts.push_back(e);sizes.push_back(bytes);
            for(size_t i=0;i<bytes/per;++i)std::memset((uint8_t*)dst+i*per,int(e+i),per);
            return true;
        };
        check(bmoe::detail::gather_expert_runs(ids,9,per,3*per,buf.data(),lookup,read_run));
        check(starts==std::vector<uint32_t>({0,3,8,11}));
        check(sizes==std::vector<size_t>({2*per,2*per,3*per,per}));
        for(size_t i=0;i<9;++i)for(size_t j=0;j<per;++j)check(buf[i*per+j]==ids[i]);
        check(!bmoe::detail::gather_expert_runs(ids,9,per,per-1,buf.data(),lookup,read_run));
        auto fail_run=[&](uint32_t e,void *dst,size_t bytes){return e!=3&&read_run(e,dst,bytes);};
        check(!bmoe::detail::gather_expert_runs(ids,9,per,3*per,buf.data(),lookup,fail_run));
    }
    std::puts("PASS bounded sparse/full gathering, contiguous cache-aware read runs, ordered payloads, read/upload failure, malformed input");
}
