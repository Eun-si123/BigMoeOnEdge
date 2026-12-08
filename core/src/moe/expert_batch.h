#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bmoe::detail {
// Assemble only selected experts in bounded, compact batches. A failed read
// cannot submit that batch. The caller invalidates the whole graph on failure.
template<class Read,class Upload>
bool expert_batches(size_t experts,size_t per,const std::vector<uint8_t>& wanted,
                    size_t byte_cap,size_t count_cap,std::vector<uint8_t>& scratch,
                    Read read,Upload upload) {
    if(!experts||experts>UINT32_MAX||!per||per>byte_cap||!count_cap||
       (!wanted.empty()&&wanted.size()!=experts))return false;
    const size_t cap=std::min({experts,count_cap,byte_cap/per});
    scratch.resize(cap*per);
    std::vector<uint32_t> ids;
    ids.reserve(cap);
    auto flush=[&] {
        if(ids.empty())return true;
        if(!upload(ids.data(),ids.size(),scratch.data(),ids.size()*per))return false;
        ids.clear();return true;
    };
    for(size_t e=0;e<experts;++e) {
        if(!wanted.empty()&&!wanted[e])continue;
        if(!read(uint32_t(e),scratch.data()+ids.size()*per,per))return false;
        ids.push_back(uint32_t(e));
        if(ids.size()==cap&&!flush())return false;
    }
    return flush();
}
}
