#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bmoe::detail {
// Assemble only selected experts in bounded, compact batches. A failed read
// cannot submit that batch. The caller invalidates the whole graph on failure.
template<class Gather,class Upload>
bool expert_batches_gather(size_t experts,size_t per,const std::vector<uint8_t>& wanted,
                    size_t byte_cap,size_t count_cap,std::vector<uint8_t>& scratch,
                    Gather gather,Upload upload) {
    if(!experts||experts>UINT32_MAX||!per||per>byte_cap||!count_cap||
       (!wanted.empty()&&wanted.size()!=experts))return false;
    const size_t cap=std::min({experts,count_cap,byte_cap/per});
    scratch.resize(cap*per);
    std::vector<uint32_t> ids;
    ids.reserve(cap);
    auto flush=[&] {
        if(ids.empty())return true;
        if(!gather(ids.data(),ids.size(),scratch.data()))return false;
        if(!upload(ids.data(),ids.size(),scratch.data(),ids.size()*per))return false;
        ids.clear();return true;
    };
    for(size_t e=0;e<experts;++e) {
        if(!wanted.empty()&&!wanted[e])continue;
        ids.push_back(uint32_t(e));
        if(ids.size()==cap&&!flush())return false;
    }
    return flush();
}

template<class Read,class Upload>
bool expert_batches(size_t experts,size_t per,const std::vector<uint8_t>& wanted,
                    size_t byte_cap,size_t count_cap,std::vector<uint8_t>& scratch,
                    Read read,Upload upload) {
    return expert_batches_gather(experts,per,wanted,byte_cap,count_cap,scratch,
        [&](const uint32_t * ids,size_t count,void * dst) {
            for(size_t i=0;i<count;++i)
                if(!read(ids[i],static_cast<uint8_t *>(dst)+i*per,per))return false;
            return true;
        },upload);
}

// IDs are unique and sorted by expert_batches_gather. Merge only consecutive
// uncached experts; never read a gap or replace a cache hit with a flash read.
template<class Cache,class Read>
bool gather_expert_runs(const uint32_t * ids,size_t count,size_t per,size_t read_cap,
                        void * dst,Cache cache,Read read) {
    if(!per||read_cap<per||(!ids&&count)||(!dst&&count))return false;
    auto * out=static_cast<uint8_t *>(dst);
    const size_t limit=read_cap/per;
    size_t i=0;
    while(i<count) {
        if(const void * hit=cache(ids[i])) {
            std::memcpy(out+i*per,hit,per);
            ++i;continue;
        }
        size_t end=i+1;
        while(end<count&&end-i<limit&&ids[end]>ids[end-1]&&
              ids[end]-ids[end-1]==1&&!cache(ids[end]))++end;
        if(!read(ids[i],out+i*per,(end-i)*per))return false;
        i=end;
    }
    return true;
}
}
