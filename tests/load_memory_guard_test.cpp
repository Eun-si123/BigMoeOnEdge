#include "load_memory_guard.h"
#include <cstdio>
#include <cstdlib>
using bmoe::detail::guarded_cache_budget;
static constexpr size_t MiB = 1024*1024;
static void eq(size_t actual,size_t expected) {
    if(actual!=expected){std::fprintf(stderr,"actual %zu expected %zu\n",actual,expected);std::exit(1);}
}
int main(){
    eq(guarded_cache_budget(0,2000*MiB,1800*MiB,540*MiB),2000*MiB);
    eq(guarded_cache_budget(1024*MiB,2000*MiB,1800*MiB,540*MiB),2000*MiB);
    eq(guarded_cache_budget(800*MiB,2000*MiB,1800*MiB,540*MiB),1576*MiB);
    eq(guarded_cache_budget(128*MiB,2000*MiB,800*MiB,540*MiB),540*MiB);
    eq(guarded_cache_budget(128*MiB,500*MiB,500*MiB,540*MiB),500*MiB);
    eq(guarded_cache_budget(128*MiB,2000*MiB,0,540*MiB),540*MiB);
    eq(guarded_cache_budget(128*MiB,0,0,540*MiB),0);
    eq(guarded_cache_budget(1023*MiB,2000*MiB,3000ull*MiB,0),1999*MiB);
    eq(guarded_cache_budget(128*MiB,2000*MiB,0,0),1);
    std::puts("PASS headroom policy: unknown/adequate memory, shrink, floor, no growth, absent cache");
}
