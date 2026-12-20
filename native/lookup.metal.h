// Embedded source, compiled locally using the OS Metal runtime. Keeping the
// kernels with the library also works on Macs without the offline compiler.
R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Params {
    uint m,w,radius,guard;
    float alpha,anchor,spread,curve,offset,dmean;
};
constant uint W [[function_constant(1)]];
constant bool flexible [[function_constant(2)]];

// Output index j refers to input j+guard. The guard can exceed the
// filter radius. Preserve every invalid value in the enlarged support.
kernel void prepare(device const short *x,device float *v,
                    constant float *taps,constant Params &p,
                    uint j [[thread_position_in_grid]]) {
    int bound=0;
    float f=0.;
    const uint r=p.radius;
    const uint first=j+p.guard-r;
    for(uint i=0;i<2*r+1;++i){
        int a=x[first+i];
        bound=max(bound,abs(a));
        f=fma(float(a),taps[i],f);
    }
    for(uint i=0;i<p.guard-r;++i) {
        bound=max(bound,abs(int(x[j+i])));
        bound=max(bound,abs(int(x[j+2*p.guard-i])));
    }
    v[j]=bound>500?1.e6f:f;
}

// Summarize groups of 32. The high bits in count request a CPU recount
// when a floating-point variance lies near the eligibility boundary.
struct Report {float peak; uint count;};
// Short comparisons. Accumulate differences from the centre sample to
// preserve precision. For subsecond alignment minimize the squared error
// along the bounded line between the early and late query projections.
kernel void windows(device const float *x,device float *dst,device Report *totals,
                    constant float2 *q,constant Params &p,
                    uint i [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    float score=-1.e35f;
    uint ok=0, check=0;
    if (i<p.m) {
        const uint w=W==0 ? p.w : W;
        const float iw=1.f/float(w), origin=x[i+w/2], bias=origin-q[w/2].x;
        float old=x[i]-q[0].x-bias;
        float sum=0., area=0., level=0., delta=0., norm=0., dot=0.;
        for(uint j=0;j<w;++j) {
            float a=x[i+j];
            float d=a-origin;
            float b=(a-q[j].x)-bias;
            float df=b-old;
            delta=fma(df,df,delta);
            norm=fma(d,d,norm);
            level=fma(b,b,level);
            if(flexible) dot=fma(b,q[j].y,dot);
            sum+=b; area+=d;
            old=b;
        }
        // Filtered gaps are marked with 1e6, beyond the entire input range.
        float var=(norm-area*area*iw)*iw;
        bool clean=origin<1.e4f && norm<1.e10f;
        check=clean && abs(var-.04f)<.00025f ? 1 : 0;
        if(clean && var>.04f) {
            ok=1;
            float avg=sum*iw+bias;
            float z=p.alpha*((level-sum*sum*iw)*iw+p.anchor*avg*avg)+delta*iw;
            if(flexible) {
                float v=dot*iw+p.anchor*p.alpha*avg*p.dmean;
                float r=clamp(v/p.curve,-1.f,1.f);
                z-=(2*v-p.curve*r)*r;
            }
            score=-z+.00006f*(1.f+p.spread+norm*iw*p.alpha);
        }
        dst[i]=score;
    }
    float high=simd_max(score);
    uint flags=simd_sum(ok+check*256);
    if(!lane)totals[i/32]=Report{high,flags};
}

inline float value(float a) { return a>1000.f?0.f:a; }
inline float sq(float x) {return x*x;}
// For 64 starts and width >=64, turn the level and finite-difference
// products into a matrix multiply. A has eight rows of the reference,
// eight samples apart. B has eight copies of the dual query shifted
// by 0 to 7 samples. The 64 entries of A*B are consecutive products.
kernel void matrixscore(device const float *x,device float *dst,device Report *totals,
                  device const float *q,constant Params &p,
                  uint tid [[thread_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float cache[256];
    const uint w=W==0 ? p.w : W;
    const uint depth=(w+14u)/8u*8u;
    const uint j=(tid-lane)*2;
    const uint last=p.m+w-2;
    const float ref=value(x[j+max(63u,w/2)]);
    simdgroup_float8x8 C=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint k=0;k<depth;k+=8){
        simdgroup_float8x8 A,B;
        simdgroup_load(A,x+j+k,8);
        simdgroup_load(B,q+k*8,8);
        simdgroup_multiply_accumulate(C,A,B,C);
    }
    simdgroup_store(C,cache+64*group,8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Evaluate the first window once per SIMD group, then use a prefix
    // sum of add/remove updates for all neighbours. The fourth lane of
    // stat counts invalid values, exactly, as small integer increments.
    float4 stat=0.f;
    float prev=ref;
    for(uint k=0;k<w;k+=32){
        uint index=j+lane+k;
        float raw=x[min(index,last)];
        float a=value(raw);
        float b=simd_shuffle_up(a,1);
        if(lane==0u)b=prev;
        if(!k && lane==0u)b=a;
        if(k+lane<w)stat+=float4(a-ref,sq(a-ref),sq(a-b),raw>1000.f?1.f:0.f);
        prev=simd_broadcast(a,31);
    }
    stat=simd_sum(stat);
    // Allow extra numerical headroom at a large jump in the reference.
    float scale=stat.y/w;
    for(uint s=0;s<64;s+=32){
        uint i=j+s+lane;
        float left=x[i],right=x[min(i+w,last)];
        float a=value(left),b=value(right);
        float4 step=float4(b-a,sq(b-ref)-sq(a-ref),
                      sq(b-value(x[min(i+w-1,last)]))-sq(a-value(x[i+1])),
                      float(right>1000.f)-float(left>1000.f));
        float4 v=stat+simd_prefix_exclusive_sum(step);
        if(s==0)stat=simd_broadcast(v+step,31);
        scale=max(scale,simd_max(v.y)/w);
        float score=-1.e35f;
        uint ok=0,check=0;
        if(i<p.m && v.w<.5f){
            float iw=1.f/w;
            float var=(v.y-v.x*(v.x*iw))*iw;
            check=abs(var-.04f)<.00025f+.00003f*scale;
            if(var>.04f){
                ok=1;
                float dot=cache[64*group+s+lane];
                float avg=v.x*iw+ref-p.offset;
                float energy=p.alpha*var+v.z*iw;
                float z=p.spread+energy-2*dot*iw+p.alpha*p.anchor*avg*avg;
                // Only a screening value. On the CPU, re-evaluate every
                // contender in double precision before retaining a position.
                score=-z+.00012f*(1.f+p.spread+energy+abs(ref)*sqrt(p.spread))
                         +.00003f*p.alpha*scale;
            }
        }
        dst[i]=score;
        float high=simd_max(score);
        uint flags=simd_sum(ok+check*256);
        if(!lane)totals[i/32]=Report{high,flags};
    }
}
)METAL"
