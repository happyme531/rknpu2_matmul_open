#include "rk_npu_moe_w8.h"
#include "rk_npu_trace.h"
#include "rk_npu_matmul.h"
#include "rk_npu_internal.h"
#include "rk_npu_moe_regs.h"
#include "rk_npu_moe_w4_internal.h"
#include "rk_npu_moe_cpu.h"
#include "rk_npu_i4_cpu.h"
#include "rk_npu_i4_regs.h"
#include "rk_npu_i4_bounds.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>
#include <omp.h>
#include <sys/ioctl.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rknpu2_matmul_open::moe {
constexpr int I=512; // The optional DPU recipe currently supports this width.
using Clock=std::chrono::steady_clock;
static double us(Clock::time_point begin) {
    return std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
}
struct Failure { int code; };
static void check(int code) { if(code)throw Failure{code}; }
struct Device {
    rk_npu_ctx* ctx;
    rk_npu_iommu_domain* domain;
    explicit Device(rk_npu_iommu_domain* source):ctx(source->ctx),
        domain(rk_npu_iommu_domain_create(ctx,source->id)) {
        if(!domain)throw Failure{RK_NPU_ERR_NOMEM};
    }
    ~Device(){rk_npu_iommu_domain_free(domain);}
};
struct Buffer {
    rk_npu_mem mem{};
    rk_npu_ctx* ctx=nullptr;
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){if(ctx)rk_npu_mem_free(ctx,&mem);}
    void alloc(Device& d,size_t bytes,uint32_t flags=RK_NPU_MEM_DATA_DEFAULT) {
        if(ctx)throw std::runtime_error("duplicate buffer alloc");
        check(rk_npu_mem_alloc(d.domain,bytes,flags,&mem));ctx=d.ctx;
    }
    rk_npu_mem view(size_t offset,size_t bytes) const {
        rk_npu_mem v{};check(rk_npu_mem_view(&mem,offset,bytes,&v));return v;
    }
    void sync(size_t bytes,rk_npu_sync_dir direction) {
        auto v=view(0,bytes);check(rk_npu_mem_sync(ctx,&v,direction));
    }
};
struct MiddleItem {
    int core,rows;
    uint64_t input,coeff,output;
    float scale;
    bool gate;
};
struct Commands {
    Buffer cmd,task;
    uint32_t start[3]{},count[3]{};
    size_t capacity=0,slot_qwords=0,copy_body_size=0,copy_slot_qwords=0;
    std::array<size_t,7> copy_patch{};
    std::array<uint64_t,7> copy_tags{};
    std::vector<size_t> previous_ends;
    struct MiddleTemplate {
        size_t body=0;
        std::array<size_t,5> offsets{};
        std::array<uint64_t,5> tags{};
    };
    std::array<MiddleTemplate,2> middle_templates;
    void alloc(Device& d,size_t max_tasks,size_t words=80) {
        cmd.alloc(d,max_tasks*words*8,RK_NPU_MEM_NON_CACHEABLE);
        task.alloc(d,max_tasks*sizeof(rknpu_task),RK_NPU_MEM_KERNEL_MAPPING);
        capacity=max_tasks;slot_qwords=words;
    }
    void build(const std::vector<rknpu2_matmul_open::detail::I8GroupItem>& items) {
        if(items.empty()){std::fill_n(start,3,0);std::fill_n(count,3,0);return;}
        check(rknpu2_matmul_open::detail::build_i8_group(items,&cmd.mem,&task.mem,start,count));
    }
    void build_i4(const std::vector<rknpu2_matmul_open::detail::I8GroupItem>& items,const Commands* i8=nullptr) {
        size_t index=0;
        std::memset(task.mem.vaddr,0,task.mem.size);
        for(int core=0;core<3;++core) {
            start[core]=uint32_t(index);
            std::vector<std::vector<uint64_t>> bodies;
            std::vector<int> bases;
            for(const auto& item:items)if(item.core==core) {
                if(index>=capacity)throw Failure{RK_NPU_ERR_NOMEM};
                bodies.emplace_back();const auto& c=*item.cfg;
                check(rknpu2_matmul_open::detail::make_i4_regs(c.M*2,c.K,c.N,item.input->dma_addr,
                    item.weight->dma_addr,item.output->dma_addr,bodies.back()));
                bases.push_back(int(index++*slot_qwords));
            }
            // Both INT4 and INT8 GEMMs enable CNA/CORE/DPU (13). Each body
            // programs its precision. Keep DPU-RDMA gather as a separate job.
            if(i8)for(uint32_t j=0;j<i8->count[core];++j) {
                if(index>=capacity)throw Failure{RK_NPU_ERR_NOMEM};
                const auto& t=static_cast<const rknpu_task*>(i8->task.mem.vaddr)[i8->start[core]+j];
                const auto* body=static_cast<const uint64_t*>(i8->cmd.mem.vaddr)+(t.regcmd_addr-i8->cmd.mem.dma_addr)/8;
                if(t.regcfg_amount+4>slot_qwords)throw Failure{RK_NPU_ERR_PARAM};
                bodies.emplace_back(body,body+t.regcfg_amount);bases.push_back(int(index++*slot_qwords));
            }
            count[core]=uint32_t(index)-start[core];
            if(count[core])rknpu2_matmul_open::detail::write_chain(static_cast<uint64_t*>(cmd.mem.vaddr),
                static_cast<rknpu_task*>(task.mem.vaddr)+start[core],cmd.mem.dma_addr,
                bodies,bases,{13,0,13});
        }
    }
    void prepare_copies() {
        if(copy_body_size)return;
        const auto body=copy_i8_body({0,0,32,1});
        copy_body_size=body.size();copy_slot_qwords=align_up(int(body.size())+4,2);
        if(capacity*copy_slot_qwords*8>cmd.mem.size || capacity*sizeof(rknpu_task)>task.mem.size)
            throw std::runtime_error("copy template arena overflow");
        const std::array<uint32_t,7> addresses{0x4020,0x4024,0x403c,0x4058,0x40c0,0x5014,0x5018};
        for(size_t i=0;i<addresses.size();++i) {
            auto found=std::find_if(body.begin(),body.end(),[&](uint64_t word){return (word&0xffff)==addresses[i];});
            if(found==body.end())throw std::runtime_error("missing copy template field");
            copy_patch[i]=size_t(found-body.begin());
            copy_tags[i]=*found&0xffff00000000ffffull;
        }
        auto* commands=static_cast<uint64_t*>(cmd.mem.vaddr);
        auto* descriptors=static_cast<rknpu_task*>(task.mem.vaddr);
        std::memset(descriptors,0,capacity*sizeof(rknpu_task));
        for(size_t i=0;i<capacity;++i) {
            auto* slot=commands+i*copy_slot_qwords;
            std::copy(body.begin(),body.end(),slot);
            slot[copy_body_size]=::E(T_PC_REG,R_PC_BASE_ADDRESS,uint32_t(cmd.mem.dma_addr+(i+1)*copy_slot_qwords*8));
            slot[copy_body_size+1]=::E(T_PC_REG,R_PC_REGISTER_AMOUNTS,ceil_div(int(copy_body_size),2)+1);
            slot[copy_body_size+2]=::E(T_VERSION,0,0);
            slot[copy_body_size+3]=::E(T_PC,R_OPERATION_ENABLE,24);
            if(copy_slot_qwords>copy_body_size+4)slot[copy_body_size+4]=0;
            auto& descriptor=descriptors[i];
            descriptor.regcmd_addr=cmd.mem.dma_addr+i*copy_slot_qwords*8;
            descriptor.regcfg_amount=uint32_t(copy_body_size);
            descriptor.enable_mask=24;descriptor.int_mask=0x300;descriptor.int_clear=0x1ffff;
        }
    }
    size_t build_gather(const std::vector<rknpu2_matmul_open::detail::I8GroupItem>& items,
                        const std::vector<std::vector<I8Copy>>& copies) {
        if(items.size()!=copies.size())throw std::runtime_error("copy/job count mismatch");
        prepare_copies();
        // A separate copy submission completes gathering before GEMM starts.
        // Each physical core owns disjoint outputs.
        auto* commands=static_cast<uint64_t*>(cmd.mem.vaddr);
        // Restore old core ends before rewriting this call's three boundaries.
        for(size_t end:previous_ends) {
            auto* tail=commands+end*copy_slot_qwords+copy_body_size;
            tail[0]=::E(T_PC_REG,R_PC_BASE_ADDRESS,uint32_t(cmd.mem.dma_addr+(end+1)*copy_slot_qwords*8));
            tail[1]=::E(T_PC_REG,R_PC_REGISTER_AMOUNTS,ceil_div(int(copy_body_size),2)+1);
        }
        previous_ends.clear();
        size_t total=0;
        for(int core=0;core<3;++core) {
            start[core]=uint32_t(total);
            for(size_t i=0;i<items.size();++i)if(items[i].core==core) {
                for(const auto& copy:copies[i]) {
                    validate_i8_copy(copy);
                    if(total>=capacity)throw std::runtime_error("copy count exceeds arena");
                    auto* slot=commands+total*copy_slot_qwords;
                    const uint32_t channels=uint32_t(copy.channels-1),stride=uint32_t(copy.destination_rows*16);
                    const std::array<uint32_t,7> values{uint32_t(copy.destination),stride,(channels<<16)|channels,
                        channels,stride,channels,uint32_t(copy.source)};
                    for(size_t field=0;field<copy_patch.size();++field) {
                        slot[copy_patch[field]]=copy_tags[field]|(uint64_t(values[field])<<16);
                    }
                    ++total;
                }
            }
            count[core]=uint32_t(total)-start[core];
            if(count[core]) {
                const size_t end=total-1;previous_ends.push_back(end);
                auto* tail=commands+end*copy_slot_qwords+copy_body_size;
                tail[0]=::E(T_NOP,0,0);tail[1]=::E(T_PC_REG,R_PC_REGISTER_AMOUNTS,0);
            }
        }
        return total;
    }
    void prepare_middle() {
        if(middle_templates[0].body)return;
        if(capacity%2)throw std::runtime_error("middle tasks require gate/up pairs");
        std::array<std::vector<uint64_t>,2> bodies;
        for(int kind=0;kind<2;++kind) {
            bodies[kind]=middle_body(1,I,0,0,0,1.f,kind==0);
            auto& t=middle_templates[kind];t.body=bodies[kind].size();
            if(t.body+4>slot_qwords)throw std::runtime_error("middle register slot overflow");
            const uint32_t addresses[]={0x4020,0x4048,0x5018,kind==0?0x502cu:0x5038u,0x504c};
            for(size_t f=0;f<t.offsets.size();++f) {
                auto it=std::find_if(bodies[kind].begin(),bodies[kind].end(),[&](uint64_t w){return (w&65535)==addresses[f];});
                if(it==bodies[kind].end())throw std::runtime_error("missing middle patch field");
                t.offsets[f]=size_t(it-bodies[kind].begin());t.tags[f]=*it&0xffff00000000ffffull;
            }
        }
        auto* commands=static_cast<uint64_t*>(cmd.mem.vaddr);
        auto* descriptors=static_cast<rknpu_task*>(task.mem.vaddr);
        for(size_t index=0;index<capacity;++index) {
            const auto& t=middle_templates[index%2];
            auto* slot=commands+index*slot_qwords;
            std::copy(bodies[index%2].begin(),bodies[index%2].end(),slot);
            slot[t.body]=::E(T_PC_REG,R_PC_BASE_ADDRESS,uint32_t(cmd.mem.dma_addr+(index+1)*slot_qwords*8));
            slot[t.body+1]=::E(T_PC_REG,R_PC_REGISTER_AMOUNTS,uint32_t(ceil_div(int(middle_templates[(index+1)%2].body),2)+1));
            slot[t.body+2]=::E(T_VERSION,0,0);slot[t.body+3]=::E(T_PC,R_OPERATION_ENABLE,24);
            auto& descriptor=descriptors[index];descriptor={};
            descriptor.regcmd_addr=cmd.mem.dma_addr+index*slot_qwords*8;
            descriptor.regcfg_amount=uint32_t(t.body);
            descriptor.enable_mask=24;descriptor.int_mask=0x300;descriptor.int_clear=0x1ffff;
        }
    }
    size_t build_middle(const std::vector<MiddleItem>& items,int cores) {
        if(items.size()>capacity)throw std::runtime_error("middle task arena overflow");
        prepare_middle();
        auto* commands=static_cast<uint64_t*>(cmd.mem.vaddr);
        for(size_t end:previous_ends) {
            auto* tail=commands+end*slot_qwords+middle_templates[end%2].body;
            tail[0]=::E(T_PC_REG,R_PC_BASE_ADDRESS,uint32_t(cmd.mem.dma_addr+(end+1)*slot_qwords*8));
            tail[1]=::E(T_PC_REG,R_PC_REGISTER_AMOUNTS,uint32_t(ceil_div(int(middle_templates[(end+1)%2].body),2)+1));
        }
        previous_ends.clear();
        size_t total=0;
        for(int core=0;core<cores;++core) {
            start[core]=uint32_t(total);
            for(const auto& item:items)if(item.core==core) {
                if(item.gate!=(total%2==0) || item.rows<1 || item.rows>128 ||
                   (item.input|item.coeff|item.output)>UINT32_MAX ||
                   ((item.input|item.coeff|item.output)&15))throw std::runtime_error("invalid middle item");
                const auto& t=middle_templates[total%2];
                const uint32_t values[]={uint32_t(item.output),uint32_t(half_bits(item.scale))<<16,
                    uint32_t(item.input),uint32_t(item.coeff),uint32_t(item.rows-1)*16};
                auto* slot=commands+total*slot_qwords;
                for(size_t f=0;f<t.offsets.size();++f)slot[t.offsets[f]]=t.tags[f]|(uint64_t(values[f])<<16);
                ++total;
            }
            count[core]=uint32_t(total)-start[core];
            if(count[core]) {
                const size_t end=total-1;previous_ends.push_back(end);
                auto* tail=commands+end*slot_qwords+middle_templates[end%2].body;
                tail[0]=::E(T_NOP,0,0);tail[1]=::E(T_PC_REG,R_PC_REGISTER_AMOUNTS,0);
            }
        }
        for(int core=cores;core<3;++core)start[core]=count[core]=0;
        return total;
    }
    void build_lut(int cores,uint64_t input,uint64_t output) {
        if(cores>int(capacity))throw std::runtime_error("LUT arena overflow");
        auto* commands=static_cast<uint64_t*>(cmd.mem.vaddr);
        auto* descriptors=static_cast<rknpu_task*>(task.mem.vaddr);
        for(int core=0;core<cores;++core) {
            auto body=middle_lut_load(input,output+size_t(core)*32);
            if(body.size()+4>slot_qwords)throw std::runtime_error("LUT register slot overflow");
            start[core]=uint32_t(core);count[core]=1;
            auto* slot=commands+size_t(core)*slot_qwords;
            std::copy(body.begin(),body.end(),slot);
            slot[body.size()]=::E(T_NOP,0,0);
            slot[body.size()+1]=::E(T_PC_REG,R_PC_REGISTER_AMOUNTS,0);
            slot[body.size()+2]=::E(T_VERSION,0,0);
            slot[body.size()+3]=::E(T_PC,R_OPERATION_ENABLE,24);
            auto& descriptor=descriptors[core];descriptor={};
            descriptor.regcmd_addr=cmd.mem.dma_addr+size_t(core)*slot_qwords*8;
            descriptor.regcfg_amount=uint32_t(body.size());
            descriptor.enable_mask=24;descriptor.int_mask=0x300;descriptor.int_clear=0x1ffff;
        }
        for(int core=cores;core<3;++core)start[core]=count[core]=0;
    }
    size_t run(Device& d,int cores,uint32_t timeout) {
        const int total=int(count[0]+count[1]+count[2]);
        if(!total)return 0;
        while(cores>1 && !count[cores-1])--cores;
        for(int core=0;core<cores;++core)if(!count[core])throw Failure{RK_NPU_ERR_PARAM};
        // Homogeneous copy or GEMM chain. Never issue a userspace reset.
        rknpu_submit request{};
        request.flags=RKNPU_JOB_PC|RKNPU_JOB_PINGPONG;
        request.timeout=timeout;request.task_number=uint32_t(total);
        request.task_obj_addr=task.mem.obj_addr;request.core_mask=(1u<<cores)-1;
        request.fence_fd=-1;request.iommu_domain_id=rk_npu_iommu_domain_id(d.domain);
        for(int core=0;core<cores;++core)
            request.subcore_task[cores==3?core+2:core]={start[core],count[core]};
        if(ioctl(d.ctx->fd,IOCTL_SUBMIT,&request)<0)
            throw Failure{RK_NPU_ERR_SUBMIT};
        return size_t(total);
    }
};

static bool valid(const rk_npu_moe_w8_weight_config& c) {
    return c.hidden>=64 && c.hidden%32==0 &&
        c.intermediate>=32 && c.intermediate<=512 && c.intermediate%32==0 &&
        c.routed_experts>=1 &&
        (c.shared_expert==0 || c.shared_expert==1);
}
static bool same(const rk_npu_moe_w8_weight_config& a,const rk_npu_moe_w8_weight_config& b) {
    return a.hidden==b.hidden && a.intermediate==b.intermediate &&
        a.routed_experts==b.routed_experts && a.shared_expert==b.shared_expert;
}
static bool valid(const rk_npu_moe_w8_config& c,int max_top=8) {
    return c.struct_size==sizeof(c) && valid(c.weights) && c.max_rows>=1 && c.max_rows<=256 &&
        c.top_k>=1 && c.top_k<=std::min(c.weights.routed_experts,max_top) &&
        c.npu_cores>=1 && c.npu_cores<=3 && c.cpu_threads>=1 && c.cpu_threads<=4 &&
        (c.native_input==0 || c.native_input==1) && c.timeout_ms>=1 && c.timeout_ms<=60000 &&
        (c.middle==RK_NPU_MOE_MIDDLE_CPU ||
         (c.middle==RK_NPU_MOE_MIDDLE_NPU_LUT && c.weights.intermediate==512));
}
template<class F> static void workers(int count,const F& function) {
#pragma omp parallel for num_threads(count) schedule(static)
    for(int worker=0;worker<count;++worker)function(worker);
}
// Public input validation returns zero: exceptions cannot cross OpenMP.
// Internal activations use the finite/representable contract in rk_npu_moe_cpu.h.
template<bool ValidateInput> static float quantize(const float* input,int size,int8_t* output) {
    float maximum=0;
    for(int i=0;i<size;++i) {
        if constexpr(ValidateInput)if(!std::isfinite(input[i]))return 0;
        maximum=std::max(maximum,std::abs(input[i]));
    }
    const float scale=maximum?maximum/127.f:1.f, inv=1.f/scale;
    if constexpr(ValidateInput)if(!(scale>0) || !std::isfinite(inv))return 0;
    int i=0;
#if defined(__aarch64__)
    const auto inverse=vdupq_n_f32(inv);
    const auto lo=vdupq_n_s32(-127),hi=vdupq_n_s32(127);
    for(;i+16<=size;i+=16) {
        auto convert=[&](int off){return vmaxq_s32(lo,vminq_s32(hi,
            vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input+i+off),inverse))));};
        vst1q_s8(output+i,vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(convert(0)),vqmovn_s32(convert(4)))),
                                     vqmovn_s16(vcombine_s16(vqmovn_s32(convert(8)),vqmovn_s32(convert(12))))));
    }
#endif
    for(;i<size;++i) {
        const float x=std::max(-127.f,std::min(127.f,input[i]*inv));
        const float floor=std::floor(x),fraction=x-floor;
        int value=int(floor);
        if(fraction>.5f || (fraction==.5f && (value&1)))++value;
        output[i]=int8_t(value);
    }
    return scale;
}
// Native INT4 is high-nibble-first. Each K32 high/low row occupies 16 bytes.
static void split32(const int8_t* q,uint8_t* high,uint8_t* low) {
#if defined(__aarch64__)
    for(int j=0;j<32;j+=16) {
        const auto v=vreinterpretq_u8_s8(vld1q_s8(q+j));
        const auto h=vshrq_n_u8(v,4),l=veorq_u8(vandq_u8(v,vdupq_n_u8(15)),vdupq_n_u8(8));
        auto pack=[](uint8x16_t x){return vorr_u8(vshl_n_u8(vget_low_u8(vuzp1q_u8(x,x)),4),vget_low_u8(vuzp2q_u8(x,x)));};
        vst1_u8(high+j/2,pack(h));vst1_u8(low+j/2,pack(l));
    }
#else
    for(int j=0;j<32;j+=2) {
        const uint8_t a=uint8_t(q[j]),b=uint8_t(q[j+1]);
        high[j/2]=(a&240)|(b>>4);low[j/2]=uint8_t(((a&15)^8)<<4)|((b&15)^8);
    }
#endif
}
static void pack_w4(int k,int n,const int8_t* src,rk_npu_mem& dst,std::vector<int32_t>& correction) {
    rknpu2_matmul_open::detail::I4WeightBound bound;
    check(rknpu2_matmul_open::detail::bound_i4_weights(k,n,src,k,bound));
    correction.assign(n,0);
    for(int row=0;row<k;++row)for(int col=0;col<n;++col)correction[col]+=8*src[size_t(row)*n+col];
    check(rknpu2_matmul_open::detail::pack_i4_weights(k,n,0,k,k,n,src,static_cast<uint8_t*>(dst.vaddr)));
}
enum class Mode { W8, RoutedW4SharedW8, W4 };
static bool expert_is_w4(Mode mode,int expert,int routed) {
    return mode==Mode::W4 || (mode==Mode::RoutedW4SharedW8 && expert<routed);
}
static bool uses_w8(Mode mode,const rk_npu_moe_w8_weight_config& c) {
    return mode==Mode::W8 || (mode==Mode::RoutedW4SharedW8 && c.shared_expert);
}
static int gate_tile(Mode mode,int hidden) {
    return mode!=Mode::W8?std::min(hidden,512):hidden;
}
static bool can_use_full_gate(int hidden) {
    return hidden>512 && hidden<=rknpu2_matmul_open::detail::I4_K_TILE_MAX;
}
// W4 corrections are multiples of eight. Use the low bits of the last down
// correction to tag the record without adding a page to its aligned stride.
constexpr int32_t record_tag_mask=7, record_sliced=1, record_full_k=2, record_k1024=3;
static bool valid_w4(const rk_npu_moe_w8_weight_config& c) {
    return valid(c) && c.hidden%64==0 && c.intermediate%64==0 &&
        c.hidden<=rknpu2_matmul_open::detail::I4_N_TILE_MAX;
}
struct Weights {
    Device device;
    rk_npu_moe_w8_weight_config config;
    Buffer gate,down,coeff;
    std::vector<std::shared_ptr<Buffer>> gate_owner,down_owner;
    std::vector<rk_npu_mem> gw,dw;
    std::vector<int> gate_tiles;
    std::vector<std::vector<float>> gs,ds;
    bool lut_scales=true;
    Mode mode;
    uint64_t packed_blob_bytes=0; // Immutable once construction completes.
    std::vector<std::vector<int32_t>> gcor,dcor;
    Weights(rk_npu_iommu_domain* domain,const rk_npu_moe_w8_weight_config& c,
            const rk_npu_moe_w8_expert* experts,Mode recipe=Mode::W8,
            const rk_npu_moe_w8_expert* shared=nullptr,bool certify_full_k=false):device(domain),config(c),mode(recipe) {
        const int H=c.hidden,N=c.intermediate,count=c.routed_experts+c.shared_expert;
        std::vector<std::shared_ptr<Buffer>> gate_banks,down_banks;
        const bool w4=mode!=Mode::W8,has_w8=uses_w8(mode,c);
        const int w4_count=w4?c.routed_experts+(mode==Mode::W4?c.shared_expert:0):0;
        gate_tiles.assign(count,H);
        std::fill_n(gate_tiles.begin(),w4_count,gate_tile(mode,H));
        uint32_t bank_flags=RK_NPU_MEM_DATA_DEFAULT;
        if(device.ctx->iommu_enabled && device.ctx->driver_version>=908)
            bank_flags|=RK_NPU_MEM_IOMMU_LIMIT_IOVA_ALIGNMENT;
        const int bank_experts=std::max<size_t>(1,(16u<<20)/(size_t(H)*N));
        if(w4) {
            // Bound individual IOVA allocations while keeping every expert resident.
            for(int first=0;first<w4_count;first+=bank_experts) {
                const size_t entries=std::min(bank_experts,w4_count-first);
                auto g=std::make_shared<Buffer>(),d=std::make_shared<Buffer>();
                g->alloc(device,entries*H*N,bank_flags);
                d->alloc(device,entries*N*H/2,bank_flags);
                gate_banks.push_back(std::move(g));down_banks.push_back(std::move(d));
            }
        }
        if(has_w8) {
            const size_t entries=mode==Mode::W8?count:c.shared_expert;
            gate.alloc(device,entries*H*N*2,bank_flags);
            down.alloc(device,entries*N*H,bank_flags);
        }
        gcor.resize(count);dcor.resize(count);
        gw.resize(count);dw.resize(count);gs.resize(count);ds.resize(count);
        if(w4){gate_owner.resize(count);down_owner.resize(count);}
        if(N==512 && !w4) {
            coeff.alloc(device,size_t(count)*6144);
            std::memset(coeff.mem.vaddr,0,coeff.mem.size);
        } else lut_scales=false;
        for(int e=0;e<count;++e) {
            const bool i4=expert_is_w4(mode,e,c.routed_experts);
            if(i4) {
                gw[e]=gate_banks[e/bank_experts]->view(size_t(e%bank_experts)*H*N,size_t(H)*N);
                dw[e]=down_banks[e/bank_experts]->view(size_t(e%bank_experts)*N*H/2,size_t(N)*H/2);
                gate_owner[e]=gate_banks[e/bank_experts];down_owner[e]=down_banks[e/bank_experts];
            } else {
                const size_t offset=mode==Mode::W8?e:0;
                gw[e]=gate.view(offset*H*N*2,size_t(H)*N*2);
                dw[e]=down.view(offset*N*H,size_t(N)*H);
            }
            const auto* source=experts?experts+e:(e==c.routed_experts?shared:nullptr);
            if(!source) {
                gs[e].assign(2*N,1.f);ds[e].assign(H,1.f);gcor[e].assign(2*N,0);
                dcor[e].assign(H,0);
                continue;
            }
            const auto& x=*source;
            if(!x.gate_up || !x.down || !x.gate_up_scales || !x.down_scales)throw Failure{RK_NPU_ERR_PARAM};
            gs[e].assign(x.gate_up_scales,x.gate_up_scales+2*N);
            ds[e].assign(x.down_scales,x.down_scales+H);
            for(const auto* scales:{&gs[e],&ds[e]})for(float s:*scales)
                if(!(s>0) || !std::isfinite(s))throw Failure{RK_NPU_ERR_PARAM};
            if(i4) {
                rknpu2_matmul_open::detail::I4WeightBound bound;
                auto& gate_k_tile=gate_tiles[e];
                const bool try_full=(certify_full_k || mode==Mode::RoutedW4SharedW8) && can_use_full_gate(H);
                using rknpu2_matmul_open::detail::bound_i4_weights;
                if(try_full && H==2048)
                    check(bound_i4_weights(H,2*N,x.gate_up,H,bound,{1024,gate_k_tile}));
                else if(try_full)
                    check(bound_i4_weights(H,2*N,x.gate_up,H,bound,{gate_k_tile}));
                else
                    check(bound_i4_weights(H,2*N,x.gate_up,gate_k_tile,bound));
                gate_k_tile=bound.k_tile;
                gcor[e].assign(2*N,0);
                for(int row=0;row<H;++row)for(int col=0;col<2*N;++col)
                    gcor[e][col]+=8*x.gate_up[size_t(row)*2*N+col];
                for(int first=0;first<H;first+=gate_k_tile) {
                    const int width=std::min(gate_k_tile,H-first);
                    check(rknpu2_matmul_open::detail::pack_i4_weights(H,2*N,first,width,width,2*N,
                        x.gate_up,static_cast<uint8_t*>(gw[e].vaddr)+size_t(first)*N));
                }
                pack_w4(N,H,x.down,dw[e],dcor[e]);
            } else {
                rk_npu_matmul_i8_config gc,dc;
                rk_npu_matmul_i8_config_init(&gc,1,2*N,H);rk_npu_matmul_i8_config_init(&dc,1,H,N);
                check(rknpu2_matmul_open::detail::pack_i8_b(&gc,x.gate_up,&gw[e]));check(rknpu2_matmul_open::detail::pack_i8_b(&dc,x.down,&dw[e]));
            }
            if(N==512 && !w4) {
                auto* bytes=static_cast<uint8_t*>(coeff.mem.vaddr)+size_t(e)*6144;
                auto* g=reinterpret_cast<uint16_t*>(bytes);auto* u=reinterpret_cast<uint32_t*>(bytes+4096);
                for(int col=0;col<N;++col)try {
                    g[size_t(col/4)*8+col%4]=half_bits(gs[e][col]*middle_lut_index_scale);
                    u[col]=half_bits(gs[e][N+col]);
                } catch(const std::runtime_error&) {lut_scales=false;}
            }
        }
        if(w4)packed_blob_bytes=gw[0].size+dw[0].size+
            4*(gs[0].size()+ds[0].size()+gcor[0].size()+dcor[0].size());
        if(experts && w4) {
            for(auto& b:gate_banks)b->sync(b->mem.size,RK_NPU_SYNC_TO_DEVICE);
            for(auto& b:down_banks)b->sync(b->mem.size,RK_NPU_SYNC_TO_DEVICE);
        }
        if(has_w8 && (experts || shared)){gate.sync(gate.mem.size,RK_NPU_SYNC_TO_DEVICE);down.sync(down.mem.size,RK_NPU_SYNC_TO_DEVICE);}
        if(N==512 && !w4)coeff.sync(coeff.mem.size,RK_NPU_SYNC_TO_DEVICE);
    }
    uint64_t bytes() const {
        uint64_t sum=gate.mem.size+down.mem.size+coeff.mem.size;
        for(const auto* owners:{&gate_owner,&down_owner})
            for(auto it=owners->begin();it!=owners->end();++it)
                if(*it && std::find(owners->begin(),it,*it)==it)sum+=(*it)->mem.size;
        return sum;
    }
};
struct Assignment {int token,slot;};
struct Job {
    int expert,rows,offset,core;
    int gate_waves=1;
    bool w4=false;
    rk_npu_matmul_i8_config gcfg{},dcfg{};
    rk_npu_mem ga{},gc{},da{},dc{};
};
struct GemmTask {
    rk_npu_matmul_i8_config config{};
    rk_npu_mem input{},weight{},output{};
};
struct OutputRow {const int32_t* data;const float* scales;int rows,row;float scale;const int32_t* correction=nullptr;};
struct Workspace {
    Device device;
    rk_npu_moe_w8_config config;
    Buffer input,gate_a,gate_c,down_a,down_c,middle_gate,middle_up,lut_input,lut_output;
    Commands gather_cmd,gate_cmd,down_cmd,middle_cmd,lut_cmd,gate4_cmd,down4_cmd;
    Buffer input4;
    Mode mode;
    size_t gate_wave_stride=0;
    std::vector<float> input_scales;
    std::vector<std::vector<Assignment>> groups;
    std::vector<Assignment> ordered;
    std::vector<Job> jobs;
    std::vector<GemmTask> gate_items;
    std::vector<GemmTask> shared_gate_items,shared_down_items;
    std::vector<int8_t> input_codes;
    std::vector<OutputRow> output_rows;
    std::atomic_flag busy=ATOMIC_FLAG_INIT;
    Workspace(rk_npu_iommu_domain* domain,const rk_npu_moe_w8_config& c,Mode recipe=Mode::W8):device(domain),config(c),mode(recipe) {
        const int H=c.weights.hidden,N=c.weights.intermediate;
        const bool w4=mode!=Mode::W8,has_w8=uses_w8(mode,c.weights);
        const int gate_waves=ceil_div(H,gate_tile(mode,H));
        const size_t max=size_t(c.max_rows)*(c.top_k+c.weights.shared_expert);
        gate_wave_stride=max*2*N*4;
        if(has_w8)input.alloc(device,size_t(c.max_rows)*H);
        else input_codes.resize(size_t(c.max_rows)*H);
        gate_a.alloc(device,max*H);gate_c.alloc(device,gate_wave_stride*gate_waves);
        down_a.alloc(device,max*N);down_c.alloc(device,max*H*4);
        gate_a.sync(gate_a.mem.size,RK_NPU_SYNC_TO_DEVICE);
        gather_cmd.alloc(device,max*(w4?2:ceil_div(H,I8_COPY_MAX_CHANNELS)));gather_cmd.prepare_copies();
        if(w4) {
            input4.alloc(device,size_t(c.max_rows+1)*H);
            gate4_cmd.alloc(device,(max/32+512)*gate_waves,rknpu2_matmul_open::detail::I4_COMMAND_WORDS);
            down4_cmd.alloc(device,max/32+512,rknpu2_matmul_open::detail::I4_COMMAND_WORDS);
        }
        if(has_w8) {
            gate_cmd.alloc(device,max/32+512);down_cmd.alloc(device,max/32+512);
        }
        input_scales.resize(c.max_rows);output_rows.resize(max);
        groups.resize(c.weights.routed_experts+c.weights.shared_expert);
        for(auto& g:groups)g.reserve(max);
        ordered.resize(max);jobs.reserve(max);
        if(c.middle==RK_NPU_MOE_MIDDLE_NPU_LUT) {
            middle_gate.alloc(device,max*N*4);middle_up.alloc(device,max*N*4);
            lut_input.alloc(device,32);lut_output.alloc(device,size_t(c.npu_cores)*32);
            std::memset(lut_input.mem.vaddr,0,32);lut_input.sync(32,RK_NPU_SYNC_TO_DEVICE);
            middle_cmd.alloc(device,max*2,72);middle_cmd.prepare_middle();
            lut_cmd.alloc(device,c.npu_cores,1200);
            lut_cmd.build_lut(c.npu_cores,lut_input.mem.dma_addr,lut_output.mem.dma_addr);
        }
    }
    uint64_t bytes() const {
        uint64_t sum=0;
        for(auto* b:{&input4,&input,&gate_a,&gate_c,&down_a,&down_c,&middle_gate,&middle_up,&lut_input,&lut_output})sum+=b->mem.size;
        for(auto* c:{&gather_cmd,&gate_cmd,&down_cmd,&middle_cmd,&lut_cmd,&gate4_cmd,&down4_cmd})sum+=c->cmd.mem.size+c->task.mem.size;
        return sum;
    }
    void run(const Weights& weights,int rows,const void* source,bool f32,const float* scales,
             const int32_t* ids,const float* route_weights,float* output,rk_npu_moe_w8_timings& t) {
        const auto begin=Clock::now();auto at=begin;
        const int H=config.weights.hidden,N=config.weights.intermediate,R=config.weights.routed_experts;
        const int top=config.top_k,slots=top+config.weights.shared_expert,cores=config.npu_cores,threads=config.cpu_threads;
        const bool native=config.native_input,npu=config.middle==RK_NPU_MOE_MIDDLE_NPU_LUT;
        const bool w4=mode!=Mode::W8,has_w8=uses_w8(mode,config.weights);
        const bool mixed_chain=w4 && has_w8;
        if(mode!=weights.mode || !same(config.weights,weights.config))throw Failure{RK_NPU_ERR_PARAM};
        if(device.ctx->id!=weights.device.ctx->id || device.domain->id!=weights.device.domain->id)
            throw Failure{RK_NPU_ERR_DOMAIN};
        if(npu && !weights.lut_scales)throw Failure{RK_NPU_ERR_PARAM};
        for(int i=0;i<rows*top;++i)if(ids[i]<0 || ids[i]>=R || !std::isfinite(route_weights[i]) || route_weights[i]<0)
            throw Failure{RK_NPU_ERR_PARAM};
        auto* q=has_w8?static_cast<int8_t*>(input.mem.vaddr):input_codes.data();
        if(f32) {
            workers(threads,[&](int w){for(int r=w;r<rows;r+=threads)
                input_scales[r]=quantize<true>(static_cast<const float*>(source)+size_t(r)*H,H,q+size_t(r)*H);});
        } else {
            std::memcpy(q,source,size_t(rows)*H);std::copy(scales,scales+rows,input_scales.begin());
        }
        for(int r=0;r<rows;++r)if(!(input_scales[r]>0) || !std::isfinite(input_scales[r]))throw Failure{RK_NPU_ERR_PARAM};
        if(w4)workers(threads,[&](int worker){for(int r=worker;r<rows;r+=threads) {
            auto* dst=static_cast<uint8_t*>(input4.mem.vaddr)+size_t(r)*H;
            for(int k=0;k<H;k+=32)split32(q+size_t(r)*H+k,dst+k/2,dst+H/2+k/2);
            if(rows==1)for(int k=0;k<H;k+=32)split32(q+k,dst+H+k,dst+H+k+16);
        }});
        t.input_us=us(at);at=Clock::now();
        for(auto& g:groups)g.clear();
        for(int r=0;r<rows;++r) {
            // A zero coefficient omits the route before gathering or building GEMMs.
            for(int slot=0;slot<top;++slot)if(route_weights[r*top+slot]!=0)
                groups[ids[r*top+slot]].push_back({r,slot});
            if(config.weights.shared_expert)groups[R].push_back({r,top});
        }
        jobs.clear();
        const int tile=w4?64:(native?84:128);
        // Pack longest partitions first. At H=2048 the K512 jobs occupy
        // waves 0..3, K1024 jobs 0..1 and full-K jobs just wave 0.
        size_t multi_end=0,pair_end=0,single_end=0,gate_tasks=0;
        if(w4 && gate_tile(mode,H)<H)
            for(int e=0;e<int(groups.size());++e) {
                if(weights.gate_tiles[e]*2<H)pair_end+=groups[e].size();
                if(weights.gate_tiles[e]<H)single_end+=groups[e].size();
            }
        for(int e=0;e<int(groups.size());++e) {
            const auto& group=groups[e];
            if(group.empty())continue;
            const int waves=ceil_div(H,weights.gate_tiles[e]);
            auto& offset=waves>2?multi_end:(waves==2?pair_end:single_end);
            const bool i4=expert_is_w4(mode,e,R);
            for(size_t first=0;first<group.size();first+=tile) {
                Job j{};j.expert=e;j.rows=int(std::min<size_t>(tile,group.size()-first));j.offset=int(offset);
                j.w4=i4;j.gate_waves=waves;
                std::copy_n(group.begin()+first,j.rows,ordered.begin()+offset);
                offset+=j.rows;
                jobs.push_back(j);
                if(i4)gate_tasks+=waves;
            }
        }
        const size_t assignments=single_end;
        if(!assignments) {
            t.schedule_us=us(at);at=Clock::now();
            std::fill_n(output,size_t(rows)*H,0.f);
            t.combine_us=us(at);t.total_us=us(begin);
            return;
        }
        std::stable_sort(jobs.begin(),jobs.end(),[](const Job& a,const Job& b){return a.rows>b.rows;});
        std::array<size_t,3> cost{};
        for(auto& j:jobs) {
            j.core=int(std::min_element(cost.begin(),cost.begin()+cores)-cost.begin());
            // Shared N slices use all cores; charging their whole row job
            // to one core would skew the remaining routed placement.
            if(!mixed_chain || j.w4)cost[j.core]+=j.rows+32;
            rk_npu_matmul_i8_config_init(&j.gcfg,j.rows,2*N,H);rk_npu_matmul_i8_config_init(&j.dcfg,j.rows,H,N);
            for(auto* c:{&j.gcfg,&j.dcfg}) {
                c->a_layout=native?RK_NPU_I8_A_LAYOUT_NATIVE_K16_M16:RK_NPU_I8_A_LAYOUT_NORMAL;
                c->c_layout=RK_NPU_I8_C_LAYOUT_NATIVE_N4_M4;c->out_dtype=RK_NPU_I8_OUT_INT32;
            }
            if(npu)j.gcfg.out_dtype=RK_NPU_I8_OUT_FP32;
            j.ga=gate_a.view(size_t(j.offset)*H,size_t(j.rows)*H);j.gc=gate_c.view(size_t(j.offset)*2*N*4,size_t(j.rows)*2*N*4);
            j.da=down_a.view(size_t(j.offset)*N,size_t(j.rows)*N);j.dc=down_c.view(size_t(j.offset)*H*4,size_t(j.rows)*H*4);
            if(w4 && rows==1 && j.rows==1)j.ga=j.w4?input4.view(H,H):input.view(0,H);
        }
        t.schedule_us=us(at);at=Clock::now();
        std::vector<rknpu2_matmul_open::detail::I8GroupItem> gi,di,g4,d4,all;std::vector<std::vector<I8Copy>> copies(jobs.size());
        std::vector<MiddleItem> middle;middle.reserve(npu?size_t(rows)*slots*2:0);
        // Resize once before storing pointers in g4; retain the arena between calls.
        if(w4)gate_items.resize(gate_tasks);
        if(mixed_chain) {
            const size_t shared_tasks=size_t(ceil_div(rows,tile))*cores;
            shared_gate_items.resize(shared_tasks);
            shared_down_items.resize(shared_tasks);
        }
        size_t gate_index=0,shared_index=0;
        for(size_t index=0;index<jobs.size();++index) {
            auto& j=jobs[index];
            all.push_back({&j.gcfg,&j.ga,&weights.gw[j.expert],&j.gc,j.core});
            if(j.w4) {
                const int gate_k_tile=weights.gate_tiles[j.expert];
                for(int wave=0;wave<j.gate_waves;++wave) {
                    const int first=wave*gate_k_tile,width=std::min(gate_k_tile,H-first);
                    auto& item=gate_items[gate_index++];
                    rk_npu_matmul_i8_config_init(&item.config,j.rows,2*N,width);
                    check(rk_npu_mem_view(&j.ga,size_t(first)*j.rows,size_t(width)*j.rows,&item.input));
                    check(rk_npu_mem_view(&weights.gw[j.expert],size_t(first)*N,size_t(width)*N,&item.weight));
                    item.output=gate_c.view(size_t(wave)*gate_wave_stride+size_t(j.offset)*2*N*4,size_t(j.rows)*2*N*4);
                    g4.push_back({&item.config,&item.input,&item.weight,&item.output,j.core});
                }
            } else if(!mixed_chain)gi.push_back(all.back());
            if(j.w4)d4.push_back({&j.dcfg,&j.da,&weights.dw[j.expert],&j.dc,j.core});
            else if(!mixed_chain)di.push_back({&j.dcfg,&j.da,&weights.dw[j.expert],&j.dc,j.core});
            else {
                // Shared experts have all tokens: split their N columns across
                // cores while routed experts retain their existing K partials.
                auto split=[&](const rk_npu_matmul_i8_config& config,const rk_npu_mem& a,
                               const rk_npu_mem& b,const rk_npu_mem& c,
                               std::vector<GemmTask>& storage,
                               std::vector<rknpu2_matmul_open::detail::I8GroupItem>& items) {
                    // Native INT8 output views require at least 256 bytes,
                    // including M=1, so each N slice has at least 64 columns.
                    const int tile=std::max(64,align_up(ceil_div(config.N,cores),32));
                    for(int core=0,first=0;first<config.N;++core,first+=tile) {
                        auto& item=storage[shared_index*cores+core];
                        item.config=config;item.config.N=std::min(tile,config.N-first);item.input=a;
                        check(rk_npu_mem_view(&b,size_t(first)*config.K,size_t(item.config.N)*config.K,&item.weight));
                        check(rk_npu_mem_view(&c,size_t(first)*j.rows*4,size_t(item.config.N)*j.rows*4,&item.output));
                        items.push_back({&item.config,&item.input,&item.weight,&item.output,core});
                    }
                };
                split(j.gcfg,j.ga,weights.gw[j.expert],j.gc,shared_gate_items,gi);
                split(j.dcfg,j.da,weights.dw[j.expert],j.dc,shared_down_items,di);
                ++shared_index;
            }
            for(int row=0;row<j.rows;) {
                if(w4 && rows==1 && j.rows==1)break;
                const int token=ordered[j.offset+row].token;int run=1;
                if(j.w4) {
                    const auto src=input4.mem.dma_addr+size_t(token)*H,dst=j.ga.dma_addr+size_t(row)*32;
                    copies[index].push_back({src,dst,H/2,2*j.rows});
                    copies[index].push_back({src+H/2,dst+16,H/2,2*j.rows});
                    ++row;continue;
                }
                while(!native && (run+1)*H<=I8_COPY_MAX_CHANNELS && row+run<j.rows && ordered[j.offset+row+run].token==token+run)++run;
                for(int first=0;first<run*H;first+=I8_COPY_MAX_CHANNELS) {
                    const int width=std::min(I8_COPY_MAX_CHANNELS,run*H-first);
                    copies[index].push_back({input.mem.dma_addr+size_t(token)*H+first,
                        j.ga.dma_addr+size_t(row)*(native?16:H)+size_t(first)*(native?j.rows:1),width,native?j.rows:1});
                }
                row+=run;
            }
            if(npu)for(int row=0;row<j.rows;++row) {
                const float scale=input_scales[ordered[j.offset+row].token];
                const uint64_t base=weights.coeff.mem.dma_addr+size_t(j.expert)*6144,src=j.gc.dma_addr+size_t(row)*16,dest=uint64_t(j.offset+row)*N*4;
                middle.push_back({j.core,j.rows,src,base,middle_gate.mem.dma_addr+dest,scale,true});
                middle.push_back({j.core,j.rows,src+size_t(N)*j.rows*4,base+4096,middle_up.mem.dma_addr+dest,scale,false});
            }
        }
        t.gather_tasks=uint32_t(gather_cmd.build_gather(all,copies));
        if(has_w8){gate_cmd.build(gi);down_cmd.build(di);}
        if(w4){gate4_cmd.build_i4(g4,mixed_chain?&gate_cmd:nullptr);down4_cmd.build_i4(d4,mixed_chain?&down_cmd:nullptr);}
        if(npu)t.middle_tasks=uint32_t(middle_cmd.build_middle(middle,cores));
        t.build_us=us(at);at=Clock::now();
        if(has_w8)input.sync(size_t(rows)*H,RK_NPU_SYNC_TO_DEVICE);
        if(w4)input4.sync(size_t(rows+(rows==1))*H,RK_NPU_SYNC_TO_DEVICE);
        t.sync_us+=us(at);at=Clock::now();gather_cmd.run(device,cores,config.timeout_ms);
        t.gather_us=us(at);at=Clock::now();if(has_w8 && !mixed_chain)t.gemm_tasks+=uint32_t(gate_cmd.run(device,cores,config.timeout_ms));
        if(w4)t.gemm_tasks+=uint32_t(gate4_cmd.run(device,cores,config.timeout_ms));
        t.gate_us=us(at);at=Clock::now();
        if(npu) {
            lut_cmd.run(device,cores,config.timeout_ms);t.lut_load_us=us(at);at=Clock::now();
            middle_cmd.run(device,cores,config.timeout_ms);t.middle_npu_us=us(at);at=Clock::now();
            middle_gate.sync(assignments*N*4,RK_NPU_SYNC_FROM_DEVICE);middle_up.sync(assignments*N*4,RK_NPU_SYNC_FROM_DEVICE);
        } else {
            gate_c.sync(assignments*2*N*4,RK_NPU_SYNC_FROM_DEVICE);
            if(pair_end) {
                const int waves=multi_end?ceil_div(H,gate_tile(mode,H)):2;
                for(int wave=1;wave<waves;++wave) {
                    const size_t active_rows=wave==1?pair_end:multi_end;
                    auto active=gate_c.view(size_t(wave)*gate_wave_stride,active_rows*2*N*4);
                    check(rk_npu_mem_sync(device.ctx,&active,RK_NPU_SYNC_FROM_DEVICE));
                }
            }
        }
        t.sync_us+=us(at);at=Clock::now();
        workers(threads,[&](int worker){
            alignas(64) float hidden[512];alignas(64) int8_t hidden_q[512];
            for(size_t index=worker;index<jobs.size();index+=threads) {
                const auto& j=jobs[index];const auto* acc=static_cast<const int32_t*>(j.gc.vaddr);
                auto* target=static_cast<int8_t*>(j.da.vaddr);
                for(int row=0;row<j.rows;++row) {
                    const int offset=j.offset+row;const float sa=input_scales[ordered[offset].token];
                    float scale;
                    if(npu) {
                        const auto* g=static_cast<const float*>(middle_gate.mem.vaddr)+size_t(offset)*N;
                        const auto* u=static_cast<const float*>(middle_up.mem.vaddr)+size_t(offset)*N;
                        for(int n=0;n<N;++n)hidden[n]=g[n]*u[n];
                        scale=quantize<false>(hidden,N,hidden_q);
                        const bool zero=scale==1.f && std::all_of(hidden,hidden+N,[](float x){return x==0.f;});
                        scale=zero?1.f:scale/middle_lut_scale;
                        if(!native)std::memcpy(target+size_t(row)*N,hidden_q,N);
                        else for(int k=0;k<N;k+=16)std::memcpy(target+size_t(k/16)*j.rows*16+row*16,hidden_q+k,16);
                    } else {
                        const MiddleRow middle{acc,j.w4?weights.gcor[j.expert].data():nullptr,
                            weights.gs[j.expert].data(),sa,j.rows,row,N,
                            j.gate_waves,size_t(gate_wave_stride),target,
                            j.w4?MiddleLayout::I4Native:native?MiddleLayout::I8Native:MiddleLayout::I8Normal};
                        scale=swiglu_quantize_row(middle);
                    }
                    const auto a=ordered[offset];
                    output_rows[size_t(a.token)*slots+a.slot]={static_cast<const int32_t*>(j.dc.vaddr),weights.ds[j.expert].data(),j.rows,row,scale,j.w4?weights.dcor[j.expert].data():nullptr};
                }
            }
        });
        t.middle_cpu_us=us(at);at=Clock::now();down_a.sync(assignments*N,RK_NPU_SYNC_TO_DEVICE);
        t.sync_us+=us(at);at=Clock::now();if(has_w8 && !mixed_chain)t.gemm_tasks+=uint32_t(down_cmd.run(device,cores,config.timeout_ms));
        if(w4)t.gemm_tasks+=uint32_t(down4_cmd.run(device,cores,config.timeout_ms));
        t.down_us=us(at);at=Clock::now();down_c.sync(assignments*H*4,RK_NPU_SYNC_FROM_DEVICE);
        t.sync_us+=us(at);at=Clock::now();
        workers(threads,[&](int worker){
            // For short top-16 decode, distribute disjoint channel tiles
            // instead of leaving most workers idle. Keep rank order intact.
            const bool by_channel=top>8 && rows<threads;
            const int first=by_channel?0:rows*worker/threads;
            const int last=by_channel?rows:rows*(worker+1)/threads;
            const int begin_col=by_channel?(H/64*worker/threads)*64:0;
            const int end_col=by_channel?(H/64*(worker+1)/threads)*64:H;
            for(int t0=first;t0<last;t0+=4)for(int n0=begin_col;n0<end_col;n0+=64)
            for(int token=t0;token<std::min(last,t0+4);++token)for(int n=n0;n<std::min(H,n0+64);n+=4) {
#if defined(__aarch64__)
                auto sum=vdupq_n_f32(0);
                for(int slot=0;slot<slots;++slot) {
                    if(slot<top && route_weights[token*top+slot]==0)continue;
                    const auto& r=output_rows[size_t(token)*slots+slot];
                    auto value=vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(integer4(r.data,r.rows,r.row,n,r.correction)),r.scale),vld1q_f32(r.scales+n));
                    sum=vfmaq_n_f32(sum,value,slot<top?route_weights[token*top+slot]:1.f);
                }
                vst1q_f32(output+size_t(token)*H+n,sum);
#else
                for(int lane=0;lane<4;++lane) {
                    float sum=0;
                    for(int slot=0;slot<slots;++slot) {
                        if(slot<top && route_weights[token*top+slot]==0)continue;
                        const auto& r=output_rows[size_t(token)*slots+slot];
                        const float value=(float(integer_at(r.data,r.rows,r.row,n+lane,r.correction))*r.scale)*r.scales[n+lane];
                        sum+=value*(slot<top?route_weights[token*top+slot]:1.f);
                    }
                    output[size_t(token)*H+n+lane]=sum;
                }
#endif
            }
        });
        t.combine_us=us(at);t.total_us=us(begin);
    }
};
} // namespace rknpu2_matmul_open::moe

struct rk_npu_moe_w8_weights:rknpu2_matmul_open::moe::Weights {using Weights::Weights;};
struct rk_npu_moe_w8_workspace:rknpu2_matmul_open::moe::Workspace {using Workspace::Workspace;};
extern "C" void rk_npu_moe_w8_config_init(rk_npu_moe_w8_config* c,int h,int i,int e,int shared,int top,int rows) {
    if(c)*c={sizeof(*c),{h,i,e,shared},rows,top,3,4,0,RK_NPU_MOE_MIDDLE_CPU,1000};
}
extern "C" rk_npu_moe_w8_weights* rk_npu_moe_w8_weights_create(rk_npu_iommu_domain* domain,
        const rk_npu_moe_w8_weight_config* config,const rk_npu_moe_w8_expert* experts) {
    if(!domain || !config || !experts || !rknpu2_matmul_open::moe::valid(*config))return nullptr;
    try{return new rk_npu_moe_w8_weights(domain,*config,experts);}catch(...){return nullptr;}
}
extern "C" void rk_npu_moe_w8_weights_free(rk_npu_moe_w8_weights* weights){delete weights;}
extern "C" rk_npu_moe_w8_workspace* rk_npu_moe_w8_workspace_create(rk_npu_iommu_domain* domain,
        const rk_npu_moe_w8_config* config) {
    if(!domain || !config || !rknpu2_matmul_open::moe::valid(*config))return nullptr;
    try{return new rk_npu_moe_w8_workspace(domain,*config);}catch(...){return nullptr;}
}
extern "C" void rk_npu_moe_w8_workspace_free(rk_npu_moe_w8_workspace* workspace){delete workspace;}
extern "C" uint64_t rk_npu_moe_w8_weights_device_bytes(const rk_npu_moe_w8_weights* w){return w?w->bytes():0;}
extern "C" uint64_t rk_npu_moe_w8_workspace_device_bytes(const rk_npu_moe_w8_workspace* w){return w?w->bytes():0;}

static bool overlap(const void* a,size_t na,const void* b,size_t nb) {
    const auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
    return x<=y?y-x<na:x-y<nb;
}
static int moe_run(rk_npu_moe_w8_workspace* ws,const rk_npu_moe_w8_weights* weights,int rows,
    const void* input,bool f32,const float* scales,const int32_t* ids,const float* routes,float* output,
    rk_npu_moe_w8_timings* timings) {
    if(timings)*timings={};
    if(!ws || !weights || !input || !ids || !routes || !output || (!f32 && !scales) ||
       rows<1 || rows>ws->config.max_rows)return RK_NPU_ERR_PARAM;
    const size_t values=size_t(rows)*ws->config.weights.hidden,slots=size_t(rows)*ws->config.top_k;
    if(overlap(input,values*(f32?4:1),output,values*4) || overlap(ids,slots*4,output,values*4) ||
       overlap(routes,slots*4,output,values*4) || (!f32 && overlap(scales,size_t(rows)*4,output,values*4)))return RK_NPU_ERR_PARAM;
    if(ws->busy.test_and_set(std::memory_order_acquire))return RK_NPU_ERR_BUSY;
    struct Unlock {std::atomic_flag& flag;~Unlock(){flag.clear(std::memory_order_release);}} unlock{ws->busy};
    rk_npu_moe_w8_timings result{};
    try {
        ws->run(*weights,rows,input,f32,scales,ids,routes,output,result);
        // Export the existing stage measurements through the shared trace;
        // this event's own duration is not the operator execution time.
        { RK_NPU_TRACE_EVENT("rknpu", "moe.timings", "M", rows,
            "input_us", result.input_us, "schedule_us", result.schedule_us,
            "build_us", result.build_us, "sync_us", result.sync_us,
            "gather_us", result.gather_us, "gate_us", result.gate_us,
            "middle_npu_us", result.middle_npu_us, "middle_cpu_us", result.middle_cpu_us,
            "down_us", result.down_us, "combine_us", result.combine_us,
            "lut_load_us", result.lut_load_us, "total_us", result.total_us); }
        if(timings)*timings=result;
        return RK_NPU_OK;
    }
    catch(const rknpu2_matmul_open::moe::Failure& e){return e.code;}
    catch(const std::bad_alloc&){return RK_NPU_ERR_NOMEM;}
    catch(...){return RK_NPU_ERR_PARAM;}
}
extern "C" int rk_npu_moe_w8_run_quantized(rk_npu_moe_w8_workspace* ws,const rk_npu_moe_w8_weights* w,
    int rows,const int8_t* input,const float* scales,const int32_t* ids,const float* routes,float* out,rk_npu_moe_w8_timings* t) {
    return moe_run(ws,w,rows,input,false,scales,ids,routes,out,t);
}
extern "C" int rk_npu_moe_w8_run_f32(rk_npu_moe_w8_workspace* ws,const rk_npu_moe_w8_weights* w,
    int rows,const float* input,const int32_t* ids,const float* routes,float* out,rk_npu_moe_w8_timings* t) {
    return moe_run(ws,w,rows,input,true,nullptr,ids,routes,out,t);
}

extern "C" rk_npu_moe_w8_weights* rk_npu_moe_w4_weights_create(rk_npu_iommu_domain* domain,
    const rk_npu_moe_w8_weight_config* c,const rk_npu_moe_w8_expert* experts) {
    if(!domain || !c || !experts || !rknpu2_matmul_open::moe::valid_w4(*c))return nullptr;
    try{return new rk_npu_moe_w8_weights(domain,*c,experts,rknpu2_matmul_open::moe::Mode::RoutedW4SharedW8);}catch(...){return nullptr;}
}
extern "C" rk_npu_moe_w8_workspace* rk_npu_moe_w4_workspace_create(rk_npu_iommu_domain* domain,
    const rk_npu_moe_w8_config* c) {
    if(!domain || !c || !rknpu2_matmul_open::moe::valid(*c) || !rknpu2_matmul_open::moe::valid_w4(c->weights) ||
       c->middle!=RK_NPU_MOE_MIDDLE_CPU || c->native_input)return nullptr;
    try{return new rk_npu_moe_w8_workspace(domain,*c,rknpu2_matmul_open::moe::Mode::RoutedW4SharedW8);}catch(...){return nullptr;}
}

extern "C" rk_npu_moe_w8_weights* rk_npu_moe_quant_weights_create(rk_npu_iommu_domain* domain,
    const rk_npu_moe_w8_weight_config* c,const rk_npu_moe_w8_expert* experts) {
    if(!domain || !c || !experts || !rknpu2_matmul_open::moe::valid_w4(*c))return nullptr;
    try{return new rk_npu_moe_w8_weights(domain,*c,experts,rknpu2_matmul_open::moe::Mode::W4);}catch(...){return nullptr;}
}
extern "C" rk_npu_moe_w8_weights* rk_npu_moe_quant_weights_create_full_k(rk_npu_iommu_domain* domain,
    const rk_npu_moe_w8_weight_config* c,const rk_npu_moe_w8_expert* experts) {
    using namespace rknpu2_matmul_open::moe;
    if(!domain || !c || !experts || !valid_w4(*c))return nullptr;
    try{return new rk_npu_moe_w8_weights(domain,*c,experts,Mode::W4,nullptr,true);}catch(...){return nullptr;}
}
extern "C" rk_npu_moe_w8_workspace* rk_npu_moe_quant_workspace_create(rk_npu_iommu_domain* domain,
    const rk_npu_moe_w8_config* c) {
    // Bound the gather list and partial buffers to the existing 256 x 8
    // envelope. Every token keeps its entire rank-ordered reduction.
    if(!domain || !c || !rknpu2_matmul_open::moe::valid(*c,16) || !rknpu2_matmul_open::moe::valid_w4(c->weights) ||
        (c->top_k>8 && (c->weights.shared_expert || c->max_rows>128)) ||
        c->middle!=RK_NPU_MOE_MIDDLE_CPU || c->native_input)return nullptr;
    try{return new rk_npu_moe_w8_workspace(domain,*c,rknpu2_matmul_open::moe::Mode::W4);}catch(...){return nullptr;}
}

extern "C" rk_npu_moe_w8_weights* rk_npu_moe_quant_slots_create(rk_npu_iommu_domain* domain,
    const rk_npu_moe_w8_weight_config* c) {
    if(!domain || !c || !rknpu2_matmul_open::moe::valid_w4(*c) || c->shared_expert)return nullptr;
    try{return new rk_npu_moe_w8_weights(domain,*c,nullptr,rknpu2_matmul_open::moe::Mode::W4);}catch(...){return nullptr;}
}

extern "C" rk_npu_moe_w8_weights* rk_npu_moe_w4_slots_create(rk_npu_iommu_domain* domain,
    const rk_npu_moe_w8_weight_config* c,const rk_npu_moe_w8_expert* shared) {
    if(!domain || !c || !shared || !rknpu2_matmul_open::moe::valid_w4(*c) || c->shared_expert!=1)return nullptr;
    try{return new rk_npu_moe_w8_weights(domain,*c,nullptr,rknpu2_matmul_open::moe::Mode::RoutedW4SharedW8,shared);}catch(...){return nullptr;}
}

extern "C" uint64_t rk_npu_moe_quant_expert_blob_bytes(const rk_npu_moe_w8_weights* w) {
    return w?w->packed_blob_bytes:0;
}

extern "C" int rk_npu_moe_quant_export_expert(const rk_npu_moe_w8_weights* w,int e,void* data,uint64_t bytes) {
    using namespace rknpu2_matmul_open::moe;
    const uint64_t need=rk_npu_moe_quant_expert_blob_bytes(w);
    if(!need || !data || bytes<need || e<0 || e>=int(w->gw.size()) ||
        !expert_is_w4(w->mode,e,w->config.routed_experts))return RK_NPU_ERR_PARAM;
    auto* p=static_cast<uint8_t*>(data);
    auto put=[&](const void* src,size_t n){std::memcpy(p,src,n);p+=n;};
    put(w->gw[e].vaddr,w->gw[e].size);
    put(w->dw[e].vaddr,w->dw[e].size);
    put(w->gs[e].data(),w->gs[e].size()*4);put(w->ds[e].data(),w->ds[e].size()*4);
    put(w->gcor[e].data(),w->gcor[e].size()*4);
    put(w->dcor[e].data(),w->dcor[e].size()*4);
    const int tile=w->gate_tiles[e],hidden=w->config.hidden;
    const int32_t tag=tile==gate_tile(w->mode,hidden)?record_sliced:
                      tile==hidden?record_full_k:record_k1024;
    const int32_t tagged=w->dcor[e].back()|tag;
    std::memcpy(p-sizeof(tagged),&tagged,sizeof(tagged));
    return RK_NPU_OK;
}

extern "C" int rk_npu_moe_quant_import_expert(rk_npu_moe_w8_weights* w,int e,const void* data,uint64_t bytes) {
    return rk_npu_moe_quant_import_expert_timed(w,e,data,bytes,nullptr);
}
extern "C" int rk_npu_moe_quant_import_expert_timed(rk_npu_moe_w8_weights* w,int e,const void* data,uint64_t bytes,
        rk_npu_moe_import_timings* timings) {
    using namespace rknpu2_matmul_open::moe;
    const uint64_t need=rk_npu_moe_quant_expert_blob_bytes(w);
    if(!need || !data || bytes<need || e<0 || e>=int(w->gw.size()) ||
        !expert_is_w4(w->mode,e,w->config.routed_experts))return RK_NPU_ERR_PARAM;
    if(timings)*timings={};
    const auto begin=timings?Clock::now():Clock::time_point{};
    try {
        const auto* p=static_cast<const uint8_t*>(data);
        int32_t tagged;
        std::memcpy(&tagged,p+need-sizeof(tagged),sizeof(tagged));
        const int32_t tag=tagged&record_tag_mask;
        const int hidden=w->config.hidden;
        int tile=gate_tile(w->mode,hidden);
        if(tag==record_full_k && can_use_full_gate(hidden))tile=hidden;
        else if(tag==record_k1024 && hidden==2048)tile=1024;
        else if(tag!=record_sliced)return RK_NPU_ERR_PARAM;
        auto get=[&](void* dst,size_t n){std::memcpy(dst,p,n);p+=n;};
        get(w->gw[e].vaddr,w->gw[e].size);get(w->dw[e].vaddr,w->dw[e].size);
        w->gate_tiles[e]=tile;
        get(w->gs[e].data(),w->gs[e].size()*4);get(w->ds[e].data(),w->ds[e].size()*4);
        get(w->gcor[e].data(),w->gcor[e].size()*4);
        get(w->dcor[e].data(),w->dcor[e].size()*4);
        w->dcor[e].back()=tagged&~record_tag_mask;
        auto at=timings?Clock::now():Clock::time_point{};
        if(timings)timings->copy_us=std::chrono::duration<double,std::micro>(at-begin).count();
        for(const auto* v:{&w->gs[e],&w->ds[e]})for(float s:*v)if(!(s>0) || !std::isfinite(s))return RK_NPU_ERR_PARAM;
        if(timings){timings->validate_us=us(at);at=Clock::now();}
        rknpu2_matmul_open::moe::check(rk_npu_mem_sync(w->device.ctx,&w->gw[e],RK_NPU_SYNC_TO_DEVICE));
        if(timings){timings->gate_sync_us=us(at);at=Clock::now();}
        rknpu2_matmul_open::moe::check(rk_npu_mem_sync(w->device.ctx,&w->dw[e],RK_NPU_SYNC_TO_DEVICE));
        if(timings){timings->down_sync_us=us(at);timings->total_us=us(begin);}
        return RK_NPU_OK;
    } catch(const rknpu2_matmul_open::moe::Failure& e) {return e.code;}
    catch(...) {return RK_NPU_ERR_PARAM;}
}

extern "C" int rk_npu_moe_quant_swap_slots(rk_npu_moe_w8_weights* a,int ai,rk_npu_moe_w8_weights* b,int bi) {
    using namespace rknpu2_matmul_open::moe;
    if(!a || !b || a->mode!=Mode::W4 || b->mode!=Mode::W4 ||
        a->config.hidden!=b->config.hidden || a->config.intermediate!=b->config.intermediate ||
        a->device.ctx!=b->device.ctx || a->device.domain->id!=b->device.domain->id ||
        ai<0 || bi<0 || ai>=int(a->gw.size()) || bi>=int(b->gw.size()))return RK_NPU_ERR_PARAM;
    std::swap(a->gw[ai],b->gw[bi]);std::swap(a->dw[ai],b->dw[bi]);
    std::swap(a->gate_tiles[ai],b->gate_tiles[bi]);
    std::swap(a->gs[ai],b->gs[bi]);std::swap(a->ds[ai],b->ds[bi]);
    std::swap(a->gcor[ai],b->gcor[bi]);std::swap(a->dcor[ai],b->dcor[bi]);
    std::swap(a->gate_owner[ai],b->gate_owner[bi]);std::swap(a->down_owner[ai],b->down_owner[bi]);
    return RK_NPU_OK;
}
