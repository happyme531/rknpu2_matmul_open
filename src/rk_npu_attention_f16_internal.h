#pragma once
#include "rk_npu_attention_f16.h"
#include "rk_npu_internal.h"
#include "rk_npu_half_bits.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace rknpu2_matmul_open::attention {
using Clock=std::chrono::steady_clock;
using Task=detail::RegisterTask;
// DPU 0x403c / RDMA 0x5014 have a hard 8192-channel limit. Use a smaller
// QK tile: an otherwise-correct native FP16 N=8192 task can leave a following
// INT8 task timing out; N=4096 passes the mixed-precision board regression.
// This is a measured safe recipe, not a claim about the undocumented cause.
// QK output channels are KV positions, independently of the PV K tile.
constexpr int QK_CHANNEL_TILE=4096;
struct Error {int code;};
struct DeviceError : Error {};
inline void check(int rc){if(rc)throw Error{rc};}
inline void check_sync(int rc){if(rc)throw DeviceError{{rc}};}
inline double elapsed(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();}
inline uint16_t half(float x){return bits::float_to_half(x);}
inline float widen(uint16_t x){return bits::half_to_float(x);}
int validate(const rk_npu_attention_f16_config& cfg);
// MLA uses independent QK/V dimensions and optionally one shared latent KV.
struct Shape {
    int key_dim=128,value_dim=128,group=4;
    bool shared_kv=false;
    float scale=0.08838834764831844f;
    bool balanced_heads=false;
    int row_alignment=4;
    int heads(const rk_npu_attention_f16_config& c,int index)const{
        return balanced_heads?c.query_heads/c.kv_heads+(index<c.query_heads%c.kv_heads):group;
    }
    int first_head(const rk_npu_attention_f16_config& c,int index)const{
        return balanced_heads?index*(c.query_heads/c.kv_heads)+std::min(index,c.query_heads%c.kv_heads):index*group;
    }
};
Shape gqa_shape(const rk_npu_attention_f16_config& cfg);
int query_engine(const rk_npu_attention_f16_config& cfg,const Shape& shape,
    int capacity,int rows,int length,rk_npu_attention_f16_sizes& out);
bool pipeline_policy()noexcept;
int query_gqa(const rk_npu_attention_f16_config& cfg,int capacity,int rows,int length,
    rk_npu_attention_f16_sizes& out,int& block_rows,bool pipeline);
void add_timings(rk_npu_attention_f16_timings& sum,const rk_npu_attention_f16_timings& part);
void validate_boolean_mask(const rk_npu_attention_f16_config& cfg,
    const rk_npu_attention_f16_boolean_mask* mask,int rows,int length);
inline uint32_t core_mask(const rk_npu_attention_f16_config& c){
    uint32_t selected=c.core_mask?c.core_mask:1;
    while(c.kv_heads>0 && __builtin_popcount(selected)>c.kv_heads)selected&=~(1u<<(31-__builtin_clz(selected)));
    return selected;
}
inline float lut_value_limit(int kv_tile){return 32752.f/(kv_tile*1.001f);}
inline int lut_chunk(int physical_rows){return physical_rows==128?65536:4096;}
inline bool lut_tasks_fit(const rk_npu_attention_f16_config& cfg,int physical_rows,
    int span,int matmul_tasks,bool split){
    const uint64_t extra=uint64_t(cfg.kv_heads)*
        ceil_div(uint64_t(physical_rows)*span,uint64_t(lut_chunk(physical_rows)))+
        (split?__builtin_popcount(core_mask(cfg)):0);
    return uint64_t(matmul_tasks)+extra<=4095;
}
inline uint64_t next_identity(){static std::atomic<uint64_t> serial{1};return serial.fetch_add(1);}
struct Lease {
    rk_npu_iommu_domain* domain;
    explicit Lease(rk_npu_iommu_domain* d):domain(d){if(!d || !d->ctx)throw Error{RK_NPU_ERR_PARAM};detail::retain_domain(d);}
    ~Lease(){detail::release_domain(domain);}
};
struct Lock {
    std::atomic<bool>& busy;
    explicit Lock(std::atomic<bool>& b):busy(b){bool no=false;if(!b.compare_exchange_strong(no,true))throw Error{RK_NPU_ERR_BUSY};}
    ~Lock(){busy.store(false,std::memory_order_release);}
};
struct Buffer {
    rk_npu_iommu_domain* domain=nullptr;
    rk_npu_mem mem{};
    // Pooled page ownership, protected by the pool mutex.
    uint32_t cache_references=0,active_references=0;
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){if(mem.handle)rk_npu_mem_free(domain->ctx,&mem);}
    void swap(Buffer& other){std::swap(domain,other.domain);std::swap(mem,other.mem);}
    void alloc(rk_npu_iommu_domain* d,uint64_t bytes,uint32_t flags=RK_NPU_MEM_DATA_DEFAULT,
        bool reclaim_on_einval=true){
        if(mem.handle || !bytes)throw Error{RK_NPU_ERR_PARAM};domain=d;
        check(reclaim_on_einval?rk_npu_mem_alloc(d,bytes,flags,&mem):
            detail::alloc_mem(d,bytes,flags,&mem,false));
    }
    void ensure(rk_npu_iommu_domain* d,uint64_t bytes,uint32_t flags=RK_NPU_MEM_DATA_DEFAULT,
        bool reclaim_on_einval=true){
        if(mem.size>=bytes)return;
        Buffer next;next.alloc(d,bytes,flags,reclaim_on_einval);swap(next);
    }
    uint16_t* data(){return static_cast<uint16_t*>(mem.vaddr);}
    const uint16_t* data()const{return static_cast<const uint16_t*>(mem.vaddr);}
    void sync(rk_npu_sync_dir dir){check_sync(rk_npu_mem_sync(domain->ctx,&mem,dir));}
    void range(uint64_t offset,uint64_t bytes,rk_npu_sync_dir dir=RK_NPU_SYNC_TO_DEVICE){
        if(!bytes)return;rk_npu_mem view{};check(rk_npu_mem_view(&mem,offset,bytes,&view));
        check_sync(rk_npu_mem_sync(domain->ctx,&view,dir));
    }
    void zero(){std::memset(mem.vaddr,0,mem.size);}
};
struct PagePool : std::enable_shared_from_this<PagePool> {
    Lease lease;
    rk_npu_attention_f16_config cfg;
    std::mutex mutex;
    const uint64_t page_bytes;
    uint64_t limit=0, allocated=0, allocated_bytes=0;
    uint64_t cache_pages=0,active_pages=0,active_page_references=0;
    std::vector<std::unique_ptr<Buffer>> free;
    PagePool(rk_npu_iommu_domain* domain,const rk_npu_attention_f16_config& config)
        :lease(domain),cfg(config),
         page_bytes(uint64_t(cfg.kv_tile)*cfg.kv_heads*(2ull*cfg.head_dim+32)*2){}
    std::shared_ptr<Buffer> borrow(uint32_t flags);
    void recycle(Buffer* page) noexcept;
    void account(const std::vector<std::shared_ptr<Buffer>>& pages,size_t first,
        int cache_delta,int active_delta);
};
// Tail layout and ownership are independent of the shared native K/V. A
// workspace slot may visit several layer caches with identical epoch values.
struct Tail : Buffer {
    int block=-1,length=0;
    uint64_t epoch=~uint64_t(0),generation=0,owner=0;
};
// Native B has N16/K32 stripes: 16 channels x 32 tokens x FP16 = 1024
// bytes. Merge adjacent channel groups to trade cache-clean bytes for ioctls.
// The denominator occupies only the first 64-byte line of its N16 stripe.
template<class F>void dirty_value_ranges(uint64_t base,int channels,int width,
    int first,int end,int groups,F&& range,bool merge_denominator=false){
    const int begin=first/32,last=ceil_div(end,32),count=channels/16;
    if(merge_denominator && groups>=count){
        range(base+uint64_t(begin)*1024,
              uint64_t(count)*width*32+uint64_t(last-1-begin)*1024+64);
        return;
    }
    for(int group=0;group<count;group+=groups){
        const int merged=std::min(groups,count-group);
        range(base+(uint64_t(group)*width*16+begin*512)*2,
              (uint64_t(merged-1)*width*16+(last-begin)*512)*2);
    }
    for(int stripe=begin;stripe<last;++stripe)
        range(base+(uint64_t(count)*width*16+stripe*512)*2,64);
}
struct DirtySyncPolicy {
    int groups=0,after=-1;
    int for_length(int length)const{return length>after?groups:0;}
};
DirtySyncPolicy experimental_dirty_sync_policy()noexcept;
inline bool paged_kv(const rk_npu_attention_f16_config& cfg) {
    return (cfg.flags & RK_NPU_ATTENTION_F16_PAGED_KV) != 0;
}
inline bool uses_stable_softmax(const rk_npu_attention_f16_config& cfg) {
    return (cfg.flags & RK_NPU_ATTENTION_F16_STABLE_SOFTMAX) != 0;
}
inline int qk_tile(const rk_npu_attention_f16_config& cfg) {
    return paged_kv(cfg) ? cfg.kv_tile : QK_CHANNEL_TILE;
}
struct Cache {
    Lease lease;
    rk_npu_attention_f16_config cfg;
    Shape shape;
    // Read once at construction; zero preserves the verified full-range path.
    DirtySyncPolicy dirty_sync=experimental_dirty_sync_policy();
    bool lut_exp=[](){const char* p=std::getenv("RK_NPU_ATTN_LUT_EXP");return !p || !std::strcmp(p,"1");}();
    std::vector<float> value_total,value_prefix;
    std::vector<uint16_t> value_absmax_prefix;
    uint64_t identity=next_identity();
    std::atomic<bool> busy{false};
    Buffer key,value;
    const bool paged = paged_kv(cfg);
    std::shared_ptr<PagePool> pool;
    std::vector<std::shared_ptr<Buffer>> pages;
    bool active=true;
    size_t key_page_words()const{return size_t(cfg.kv_tile)*shape.key_dim;}
    size_t value_page_words()const{return size_t(cfg.kv_tile)*n();}
    Buffer& k_buffer(int block){return paged?*pages[block]:key;}
    Buffer& v_buffer(int block){return paged?*pages[block]:value;}
    size_t k_offset(int hi,int position)const{
        return paged?(hi*key_page_words()+size_t(position%cfg.kv_tile)*shape.key_dim):
            (size_t(hi)*capacity+position)*shape.key_dim;
    }
    size_t v_offset(int hi,int block)const{
        return paged?(h()*key_page_words()+hi*value_page_words()):voffset(hi,block);
    }
    const uint16_t* v_data(int hi,int block)const{
        return (paged?pages[block]->data():value.data())+v_offset(hi,block);
    }
    uint16_t* v_data(int hi,int block){return v_buffer(block).data()+v_offset(hi,block);}
    Tail tail;
    int length=0,capacity=0,blocks=0;
    bool poisoned=false,dirty_append=false;
    uint64_t generation=0,epoch=0;
    int dirty_first=0,dirty_count=0;
    // Magnitude bits are ordered for finite FP16. Track V on updates so a
    // stable run can bound each FP16 PV partial without rescanning the cache.
    uint16_t value_absmax[32]{};
    explicit Cache(rk_npu_iommu_domain* d,const rk_npu_attention_f16_config& c,Shape s={},
        std::shared_ptr<PagePool> p={}):lease(d),cfg(c),shape(s),pool(std::move(p)){
        lut_exp=lut_exp && uses_stable_softmax(c);
        if(pool){
            value_absmax_prefix.resize(h());
            if(lut_exp){
                value_total.resize(size_t(h())*shape.value_dim);
                value_prefix.resize(value_total.size());
            }
        }else reserve(c.initial_capacity);
    }
    ~Cache(){if(pool && !pages.empty())pool->account(pages,0,-1,active?-1:0);}
    int h()const{return shape.shared_kv?1:cfg.kv_heads;}
    int n()const{return shape.value_dim+32;}
    size_t voffset(int hi,int block)const{return size_t(hi*blocks+block)*n()*cfg.kv_tile;}
    void reserve(int requested);
    void release_pages(size_t keep);
    void set_active(bool value);
    void load(const uint16_t* k,const uint16_t* v,int count);
    void append(const uint16_t* k,const uint16_t* v,int count,double* reserve_time=nullptr);
    void truncate(int count);
    void trim_reservation();
    void stage_tail(int span,Tail* scratch=nullptr);
    void write(int position,const uint16_t* k,const uint16_t* v,int source_stride,int source_position);
    void add_value_sum(const uint16_t* v,int count,int first);
    void add_value_bound(const uint16_t* v,int count,int first);
    // Prefix bounds for softmax mode selection; below the smallest switching
    // threshold, the full-cache bound is also sufficient and avoids a scan.
    void softmax_bounds(int count,uint16_t* out)const;
    void extend_softmax_bounds(int first,int count,uint16_t* out)const;
    const float* value_sum(int hi,int span)const{
        return span>=length?value_total.data()+size_t(hi)*shape.value_dim:
            value_prefix.data()+(size_t(span/32)*h()+hi)*shape.value_dim;
    }
    bool use_lut(const uint16_t* bounds=nullptr)const{
        if(!lut_exp || !uses_stable_softmax(cfg))return false;
        const float limit=lut_value_limit(cfg.kv_tile);
        for(int hi=0;hi<h();++hi)if(widen((bounds?bounds:value_absmax)[hi])>limit)return false;
        return true;
    }
};
struct Binding {size_t word;int kind,head,block;};
struct Graph {
    rk_npu_iommu_domain* domain;
    rk_npu_attention_f16_config cfg;
    Shape shape;
    int rows,m,span,blocks,full,tail_length,tasks=0,matmul_tasks=0;
    uint32_t task_start[3]{},task_count[3]{}; // Logical selected-core order.
    uint32_t stage_start[3][3]{},stage_count[3][3]{};
    Buffer q,score,mask,partial,regs,descriptors;
    Buffer cached_exponent,wc_exponent,fallback_regs,fallback_descriptors;
    Buffer* exponent=nullptr;
    int fallback_tasks=0;
    bool lut=false;
    bool lut_split=false;
    bool stream_scores=false, cpu_probabilities_ready=false;
    int score_workers()const{return stream_scores?std::min(4,cfg.kv_heads):1;}
    uint32_t lut_flags=RKNPU_JOB_PC;
    std::vector<uint8_t> active;
    std::vector<float> sum;
    std::vector<float> softmax_scratch;
    std::vector<Binding> bindings;
    uint16_t value_absmax[32]{};
    Cache* bound=nullptr;
    uint64_t bound_generation=~uint64_t(0),bound_tail_generation=~uint64_t(0);
    uint64_t bound_identity=0,bound_tail_address=0;
    int mask_start=-1;
    rk_npu_attention_f16_boolean_mask saved_mask{};
    bool can_lut(const Cache& cache,const uint16_t* bounds=nullptr)const{
        // Long contexts can exceed the descriptor limit after adding DPU
        // exponent tasks. Keep the existing CPU path for those geometries.
        return uses_stable_softmax(cfg) && cache.use_lut(bounds) &&
            lut_tasks_fit(cfg,m,span,matmul_tasks,lut_split);
    }
    explicit Graph(rk_npu_iommu_domain* d,const rk_npu_attention_f16_config& c,int qr,int s,Cache& cache,Shape shape,Graph* reuse=nullptr,const uint16_t* bounds=nullptr,Tail* scratch=nullptr);
    void bind(Cache& cache,const uint16_t* bounds=nullptr,Tail* scratch=nullptr);
    void update_mask(int start,const rk_npu_attention_f16_boolean_mask* boolean,int length);
    void pack_q(const uint16_t* query,int tensor_rows=0,int tensor_offset=0);
    double submit(int stage=0);
    void prepare_lut_fallback();
    void sync_scores(rk_npu_sync_dir direction);
    // Returns the actual QK + exponent + PV task count for this block.
    int process_scores(int start,const rk_npu_attention_f16_boolean_mask* mask,int length);
    double submit_pv(int start);
    void sync_output();
    void stable_softmax(int start,const rk_npu_attention_f16_boolean_mask* mask,int length);
    void center_scores(int start,const rk_npu_attention_f16_boolean_mask* mask,int length);
    void finish(void* output,int tensor_rows=0,int tensor_offset=0,bool half_output=false);
};
class Pipeline;
struct Workspace {
    Lease lease;
    rk_npu_attention_f16_config cfg;
    Shape shape;
    std::atomic<bool> busy{false};
    std::unique_ptr<Graph> graph;
    // Destroy/join the worker before releasing the primary graph or domain.
    std::unique_ptr<Pipeline> pipeline;
    const bool pipeline_enabled;
    bool poisoned=false;
    bool full_causal_prefill=false; // MLA query chunks reuse one valid-KV graph.
    template<class F>decltype(auto) protect_device(F&& run){
        try{return run();}
        catch(const DeviceError&){poisoned=true;throw;}
    }
    Workspace(rk_npu_iommu_domain* d,const rk_npu_attention_f16_config& c,Shape s={});
    ~Workspace();
    void geometry(Cache& cache,int rows,int start,rk_npu_attention_f16_timings& t,int query_end=0,Tail* scratch=nullptr);
    rk_npu_attention_f16_timings run(Cache& cache,const uint16_t* q,int rows,int start,void* output,
        const rk_npu_attention_f16_boolean_mask* mask,int tensor_rows=0,int tensor_offset=0,bool half_output=false);
    rk_npu_attention_f16_timings run_gqa(Cache& cache,const uint16_t* q,int rows,int start,void* output,
        const rk_npu_attention_f16_boolean_mask* mask,bool half_output=false);
    void prepare_gqa(Cache& cache,int rows,int start);
    int causal_rows(const Cache& cache,int rows,int start)const;
    void prepare_pipeline(Cache& cache,int rows,int start,int block_rows);
    rk_npu_attention_f16_timings run_pipeline(Cache& cache,const uint16_t* query,int rows,int start,
        void* output,const rk_npu_attention_f16_boolean_mask* mask,bool half_output,int block_rows);
};
inline void context(rk_npu_ctx* ctx,rk_npu_iommu_domain* d){if(!ctx || ctx!=d->ctx)throw Error{RK_NPU_ERR_PARAM};}
inline void compatible(const Workspace& w,const Cache& c){
    if(w.lease.domain->ctx!=c.lease.domain->ctx)throw Error{RK_NPU_ERR_PARAM};
    if(w.lease.domain->id!=c.lease.domain->id)throw Error{RK_NPU_ERR_DOMAIN};
    const bool shared=w.shape.shared_kv && c.shape.shared_kv;
    if(w.cfg.query_heads!=c.cfg.query_heads || (!shared && w.cfg.kv_heads!=c.cfg.kv_heads) ||
       w.cfg.head_dim!=c.cfg.head_dim || w.cfg.kv_tile!=c.cfg.kv_tile ||
       paged_kv(w.cfg)!=c.paged || c.cfg.max_capacity>w.cfg.max_capacity ||
       w.shape.key_dim!=c.shape.key_dim || w.shape.value_dim!=c.shape.value_dim ||
       (!shared && w.shape.group!=c.shape.group) || w.shape.shared_kv!=c.shape.shared_kv ||
       w.shape.scale!=c.shape.scale)throw Error{RK_NPU_ERR_PARAM};
}
} // namespace
struct rk_npu_attention_f16_cache : rknpu2_matmul_open::attention::Cache {
    using Cache::Cache;
};
struct rk_npu_attention_f16_workspace : rknpu2_matmul_open::attention::Workspace {
    using Workspace::Workspace;
};
struct rk_npu_attention_f16_pool {
    std::shared_ptr<rknpu2_matmul_open::attention::PagePool> pool;
};
struct rk_npu_attention_f16_prefix {
    std::shared_ptr<rknpu2_matmul_open::attention::PagePool> pool;
    std::vector<std::shared_ptr<rknpu2_matmul_open::attention::Buffer>> pages;
    std::vector<float> value_prefix;
    std::vector<uint16_t> value_absmax_prefix;
    int length;
    bool lut_exp;
};
