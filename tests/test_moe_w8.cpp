#include "rk_npu_moe_w8.h"
#include "../src/rk_npu_moe_w4_internal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
static void check(int rc){if(rc)throw std::runtime_error(rk_npu_strerror(rc));}
struct Expert {
    std::vector<int8_t> g,d;
    std::vector<float> gs,ds;
};
static float quantize(const float* x,int n,int8_t* q) {
    float maximum=0;for(int i=0;i<n;++i)maximum=std::max(maximum,std::abs(x[i]));
    const float scale=maximum?maximum/127.f:1.f,inv=1.f/scale;
    for(int i=0;i<n;++i)q[i]=int8_t(std::max(-127L,std::min(127L,std::lrint(x[i]*inv))));
    return scale;
}
static std::vector<float> oracle(int m,int h,int n,int top,int shared,
    const std::vector<Expert>& experts,const std::vector<int8_t>& input,const std::vector<float>& scales,
    const std::vector<int32_t>& ids,const std::vector<float>& routes) {
    std::vector<float> out(size_t(m)*h,0),g(2*n),hidden(n);std::vector<int8_t> q(n);
    for(int row=0;row<m;++row)for(int slot=0;slot<top+shared;++slot) {
        const auto& e=experts[slot<top?ids[row*top+slot]:experts.size()-1];
        for(int col=0;col<2*n;++col) {
            int64_t acc=0;for(int k=0;k<h;++k)acc+=int(input[size_t(row)*h+k])*int(e.g[size_t(k)*2*n+col]);
            g[col]=(float(acc)*scales[row])*e.gs[col];
        }
        for(int col=0;col<n;++col)hidden[col]=(g[col]/(1.f+std::exp(-g[col])))*g[n+col];
        const float scale=quantize(hidden.data(),n,q.data());
        for(int col=0;col<h;++col) {
            int64_t acc=0;for(int k=0;k<n;++k)acc+=int(q[k])*int(e.d[size_t(k)*h+col]);
            const float value=(float(acc)*scale)*e.ds[col];
            auto& target=out[size_t(row)*h+col];target=std::fma(value,slot<top?routes[row*top+slot]:1.f,target);
        }
    }
    return out;
}
static double relative(const std::vector<float>& got,const std::vector<float>& expected) {
    double d=0,n=0;require(got.size()==expected.size(),"output length");
    for(size_t i=0;i<got.size();++i){require(std::isfinite(got[i]),"nonfinite output");double x=double(got[i])-expected[i];d+=x*x;n+=double(expected[i])*expected[i];}
    return n?std::sqrt(d/n):(d?INFINITY:0);
}
static void short_routes(rk_npu_iommu_domain* domain,bool w4) {
    // W8 also permits a final 32-channel tile. Alternate row and channel
    // partitioning on the same workspace with different active experts.
    const int h=w4?256:224,n=64,top=8,rows=6;
    rk_npu_moe_w8_config cfg{};
    rk_npu_moe_w8_config_init(&cfg,h,n,top,0,top,rows);
    std::vector<int8_t> gate(h*2*n,1),down(n*h,1),x(rows*h,1);
    std::vector<float> gs(2*n,1.f/h),scales(rows,.25f),routes(rows*top);
    std::vector<std::vector<float>> ds(top,std::vector<float>(h));
    std::vector<rk_npu_moe_w8_expert> bank(top);
    for(int e=0;e<top;++e) {
        for(int j=0;j<h;++j)ds[e][j]=float(1+e+j%11)/n;
        bank[e]={gate.data(),gs.data(),down.data(),ds[e].data()};
    }
    std::vector<int32_t> ids(rows*top);
    for(int i=0;i<rows*top;++i)ids[i]=(i+i/top)%top;
    const auto create_weights=w4?rk_npu_moe_w4_weights_create:rk_npu_moe_w8_weights_create;
    const auto create_workspace=w4?rk_npu_moe_w4_workspace_create:rk_npu_moe_w8_workspace_create;
    auto* weights=create_weights(domain,&cfg.weights,bank.data());
    cfg.cpu_threads=1;auto* serial=create_workspace(domain,&cfg);
    cfg.cpu_threads=4;auto* parallel=create_workspace(domain,&cfg);
    require(weights&&serial&&parallel,"short route workspaces");
    for(int m:{1,3,6,2,1}) {
        for(int i=0;i<m*top;++i)routes[i]=i%top<m?0.f:1.f/(i+3);
        std::vector<float> expected(m*h),actual(m*h,std::numeric_limits<float>::quiet_NaN());
        check(rk_npu_moe_w8_run_quantized(serial,weights,m,x.data(),scales.data(),
                                          ids.data(),routes.data(),expected.data(),nullptr));
        check(rk_npu_moe_w8_run_quantized(parallel,weights,m,x.data(),scales.data(),
                                          ids.data(),routes.data(),actual.data(),nullptr));
        require(actual==expected,"short top-8 combine differs from one thread");
    }
    rk_npu_moe_w8_workspace_free(parallel);rk_npu_moe_w8_workspace_free(serial);
    rk_npu_moe_w8_weights_free(weights);
}
// Keep the large routed bank out of the small default smoke test.
static void skewed_routes(rk_npu_iommu_domain* domain,int hidden,int experts,int gate_tasks,int down_tasks) {
    constexpr int rows=256,top=8,n=32;
    rk_npu_moe_w8_config cfg{};
    rk_npu_moe_w8_config_init(&cfg,hidden,n,experts,0,top,rows);
    std::vector<int8_t> gate(size_t(hidden)*2*n,1),down(size_t(n)*hidden,1),x(size_t(rows)*hidden,1);
    std::vector<float> gs(2*n,1.f/hidden),ds(hidden),scales(rows),routes(rows*top,1.f/top);
    // Alternate token amplitudes and channel scales across N tile boundaries.
    for(int r=0;r<rows;++r)scales[r]=r%2?1.f:.5f;
    for(int j=0;j<hidden;++j)ds[j]=float(1+j%3)/n;
    std::vector<rk_npu_moe_w8_expert> bank(experts,{gate.data(),gs.data(),down.data(),ds.data()});
    std::vector<int32_t> ids(rows*top);
    // For 512 experts, the first 128 receive 13 rows and all others one.
    for(int i=0;i<rows*top;++i)ids[i]=i<experts?i:(i-experts)%128;
    std::unique_ptr<rk_npu_moe_w8_weights,decltype(&rk_npu_moe_w8_weights_free)> weights(
        rk_npu_moe_w8_weights_create(domain,&cfg.weights,bank.data()),rk_npu_moe_w8_weights_free);
    std::unique_ptr<rk_npu_moe_w8_workspace,decltype(&rk_npu_moe_w8_workspace_free)> work(
        rk_npu_moe_w8_workspace_create(domain,&cfg),rk_npu_moe_w8_workspace_free);
    require(weights&&work,"routed bank and workspace");
    std::vector<float> output(x.size());
    rk_npu_moe_w8_timings t{};
    check(rk_npu_moe_w8_run_quantized(work.get(),weights.get(),rows,x.data(),scales.data(),
                                      ids.data(),routes.data(),output.data(),&t));
    require(t.gemm_tasks==uint32_t(gate_tasks+down_tasks),"gate and down task counts");
    for(int r=0;r<rows;++r) {
        const float v=scales[r],middle=v*v/(1.f+std::exp(-v));
        for(int j=0;j<hidden;++j)
            require(std::abs(output[size_t(r)*hidden+j]-middle*n*ds[j])<1e-5f,"routed output");
    }
    std::printf("PASS H=%d experts=%d gate=%d down=%d\n",hidden,experts,gate_tasks,down_tasks);
}

int main(int argc,char** argv) try {
    const bool long_k=argc>1 && std::string(argv[1])=="--long-k";
    const bool npu=argc>1 && std::string(argv[1])=="--npu-middle";
    const bool split=argc>1 && std::string(argv[1])=="--w4-split";
    const bool wide=argc>1 && std::string(argv[1])=="--w4-wide";
    const bool w4=split || wide || (argc>1 && std::string(argv[1])=="--w4");
    const auto create_weights=w4?rk_npu_moe_w4_weights_create:rk_npu_moe_w8_weights_create;
    const auto create_workspace=w4?rk_npu_moe_w4_workspace_create:rk_npu_moe_w8_workspace_create;
    auto* ctx=rk_npu_open(nullptr);require(ctx,"open NPU");
    auto* domain=rk_npu_iommu_domain_create(ctx,15);require(domain,"create domain");
    if(argc==1){short_routes(domain,false);short_routes(domain,true);}
    if(argc>1 && std::string(argv[1])=="--route-capacity") {
        skewed_routes(domain,7936,512,640,512);
        skewed_routes(domain,9728,128,768,256);
        rk_npu_iommu_domain_free(domain);rk_npu_close(ctx);
        return 0;
    }
    const int H=wide?8128:(split?576:long_k?3840:64),N=npu?512:(w4?64:32),E=3,TOP=2,MAX=256;
    rk_npu_moe_w8_config config;rk_npu_moe_w8_config_init(&config,H,N,E,1,TOP,MAX);
    if(argc>2)config.npu_cores=std::stoi(argv[2]);
    config.middle=npu?RK_NPU_MOE_MIDDLE_NPU_LUT:RK_NPU_MOE_MIDDLE_CPU;
    std::vector<Expert> a(E+1),b(E+1);std::vector<rk_npu_moe_w8_expert> av(E+1),bv(E+1);
    for(int e=0;e<=E;++e)for(int variant=0;variant<2;++variant) {
        auto& x=(variant?b:a)[e];x.g.resize(size_t(H)*2*N);x.d.resize(size_t(N)*H);
        x.gs.assign(2*N,.0625f);x.ds.assign(H,.015625f);
        for(size_t i=0;i<x.g.size();++i)x.g[i]=int8_t(int((i*17+i/19+e*11+variant*3)%7)-3);
        // This column overflows a single INT16 partial but fits K512 + K64.
        if(split && e==1)for(int k=1;k<H;++k)x.g[size_t(k)*2*N]=-8;
        for(size_t i=0;i<x.d.size();++i)x.d[i]=int8_t(int((i*13+i/7+e*5+variant*2)%7)-3);
        (variant?bv:av)[e]={x.g.data(),x.gs.data(),x.d.data(),x.ds.data()};
    }
    auto* wa=create_weights(domain,&config.weights,av.data());
    auto* wb=create_weights(domain,&config.weights,bv.data());
    require(wa&&wb,"create weights");
    for(int native=0;native<(w4?1:2);++native) {
        config.native_input=native;
        auto* ws=create_workspace(domain,&config);require(ws,"create workspace");
        for(int rows:wide?std::vector<int>{1,5,1}:std::vector<int>{1,5,128,256,1}) {
            std::vector<int8_t> x(size_t(rows)*H);std::vector<float> scales(rows,.03125f),out(x.size(),0);
            std::vector<int32_t> ids(size_t(rows)*TOP);std::vector<float> routes(ids.size());
            for(size_t i=0;i<x.size();++i)x[i]=int8_t(int((i*7+i/5)%(w4?256:255))-(w4?128:127));
            for(int row=0;row<rows;++row)for(int slot=0;slot<TOP;++slot) {
                ids[row*TOP+slot]=(row+slot)%E;routes[row*TOP+slot]=slot?.375f:.625f;
            }
            // Duplicate indices, zero coefficients and empty experts are valid.
            ids[0]=ids[1]=0;routes[1]=0;
            for(int variant:{0,1,0}) {
                auto* w=variant?wb:wa;const auto reference=oracle(rows,H,N,TOP,1,variant?b:a,x,scales,ids,routes);
                rk_npu_moe_w8_timings timing{};
                check(rk_npu_moe_w8_run_quantized(ws,w,rows,x.data(),scales.data(),ids.data(),routes.data(),out.data(),&timing));
                const double error=relative(out,reference);
                require(error<(npu?.02:1e-6),"oracle mismatch");
                auto first=out;
                check(rk_npu_moe_w8_run_quantized(ws,w,rows,x.data(),scales.data(),ids.data(),routes.data(),out.data(),nullptr));
                require(out==first,"repeat mismatch");
                std::printf("native=%d rows=%d variant=%d relL2=%.8g\n",native,rows,variant,error);
            }
            const auto saved=out;ids[0]=E;
            require(rk_npu_moe_w8_run_quantized(ws,wa,rows,x.data(),scales.data(),ids.data(),routes.data(),out.data(),nullptr)==RK_NPU_ERR_PARAM,"reject route");
            require(out==saved,"invalid call wrote output");ids[0]=0;
            scales[0]=0;
            require(rk_npu_moe_w8_run_quantized(ws,wa,rows,x.data(),scales.data(),ids.data(),routes.data(),out.data(),nullptr)==RK_NPU_ERR_PARAM,"reject scale");
            scales[0]=1;
            std::vector<float> f(x.size(),0);
            std::vector<int8_t> fq(f.size());std::vector<float> fs(rows);
            const float anchors[]={127,-127,.5f,1.5f,2.5f,-.5f,-1.5f,-2.5f};
            for(int row=0;row<rows;++row) {
                for(int col=0;col<H;++col)f[size_t(row)*H+col]=col<8?anchors[col]:float((row*13+col*7)%63-31)/8;
                fs[row]=quantize(f.data()+size_t(row)*H,H,fq.data()+size_t(row)*H);
            }
            check(rk_npu_moe_w8_run_quantized(ws,wa,rows,fq.data(),fs.data(),ids.data(),routes.data(),out.data(),nullptr));
            const auto even=out;
            check(rk_npu_moe_w8_run_f32(ws,wa,rows,f.data(),ids.data(),routes.data(),out.data(),nullptr));
            require(out==even,"FP32/nearest-even input differs from prequantized entry");
            std::fill(f.begin(),f.end(),0.f);
            check(rk_npu_moe_w8_run_f32(ws,wa,rows,f.data(),ids.data(),routes.data(),out.data(),nullptr));
            require(std::all_of(out.begin(),out.end(),[](float value){return value==0;}),"zero output");
            f[0]=std::numeric_limits<float>::quiet_NaN();
            require(rk_npu_moe_w8_run_f32(ws,wa,rows,f.data(),ids.data(),routes.data(),out.data(),nullptr)==RK_NPU_ERR_PARAM,"reject NaN");
            f[0]=0;
            require(rk_npu_moe_w8_run_f32(ws,wa,rows,f.data(),ids.data(),routes.data(),f.data(),nullptr)==RK_NPU_ERR_PARAM,"reject alias");
        }
        rk_npu_moe_w8_workspace_free(ws);
    }
    // Fewer active jobs than requested NPU cores, no shared expert.
    auto single=config;single.weights.routed_experts=1;single.weights.shared_expert=0;single.top_k=1;
    auto* one=create_weights(domain,&single.weights,av.data());
    auto* ws=create_workspace(domain,&single);require(one&&ws,"single expert handles");
    auto* other_domain=rk_npu_iommu_domain_create(ctx,14);require(other_domain,"other domain");
    auto* foreign=create_weights(other_domain,&single.weights,av.data());require(foreign,"foreign weights");
    for(int rows:wide?std::vector<int>{1,5}:std::vector<int>{1,128,256}) {
        std::vector<int8_t> x(size_t(rows)*H,1);std::vector<float> scales(rows,.03125f),routes(rows,1),out(x.size());
        std::vector<int32_t> ids(rows,0);
        require(rk_npu_moe_w8_run_quantized(ws,foreign,rows,x.data(),scales.data(),ids.data(),routes.data(),out.data(),nullptr)==RK_NPU_ERR_DOMAIN,"domain rejection");
        check(rk_npu_moe_w8_run_quantized(ws,one,rows,x.data(),scales.data(),ids.data(),routes.data(),out.data(),nullptr));
        auto reference=oracle(rows,H,N,1,0,{a[0]},x,scales,ids,routes);
        require(relative(out,reference)<(npu?.02:1e-6),"single expert oracle");
        std::fill(routes.begin(),routes.end(),0.f);
        rk_npu_moe_w8_timings timing{};
        check(rk_npu_moe_w8_run_quantized(ws,one,rows,x.data(),scales.data(),ids.data(),routes.data(),out.data(),&timing));
        require(std::all_of(out.begin(),out.end(),[](float v){return v==0.f;}),"empty routes must clear previous output");
        require(!timing.gemm_tasks && !timing.gather_tasks && !timing.middle_tasks && timing.sync_us==0,"empty routes did device work");
        scales[0]=0;
        require(rk_npu_moe_w8_run_quantized(ws,one,rows,x.data(),scales.data(),ids.data(),routes.data(),out.data(),nullptr)==RK_NPU_ERR_PARAM,"empty routes must validate input scales");
    }
    rk_npu_moe_w8_weights_free(foreign);rk_npu_iommu_domain_free(other_domain);
    rk_npu_moe_w8_workspace_free(ws);rk_npu_moe_w8_weights_free(one);
    rk_npu_moe_w8_weights_free(wb);rk_npu_moe_w8_weights_free(wa);
    rk_npu_iommu_domain_free(domain);rk_npu_close(ctx);
    std::puts("MoE public API checks passed");return 0;
} catch(const std::exception& e){std::fprintf(stderr,"ERROR: %s\n",e.what());return 1;}
