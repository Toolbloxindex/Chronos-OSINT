// Chronos. One rolling denominator with one, two or three dot products.
// Implements the same calculation as rolling.numpy_scores. No file I/O.
#include <algorithm>
#include <cmath>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstdint>
#include <vector>
#include "unpack.h"
#ifdef CHRONOS_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

// The smoothers are symmetric. Preserve every original clock second.
// The 5-tap kernel is [b, a, 1-2(a+b), a, b].
extern "C" int prepare(const int16_t *src, int n, float a, float b,
                       float *values, int32_t *bad) {
    if (n < 5) return -1;
    bad[0] = 0;
    for (int i=0; i<n; ++i) {
        const int x = src[i];
        const bool ok = (x >= -500 && x <= 500);
        values[i] = ok ? (float)x : 0.f;
        bad[i+1] = bad[i]+(int)!ok;
    }
    // Read the original samples only. The prefix mask excludes every
    // window close enough for a missing reading to affect its score.
    const float mid = 1.f-2.f*(a+b);
    for (int i=2; i<n-2; ++i) {
        const float side = a*(src[i+1]+src[i-1])+b*(src[i+2]+src[i-2]);
        values[i] = bad[i+3]==bad[i-2] ? mid*src[i]+side : 0.f;
    }
    return 0;
}

static inline double square(double x) { return x*x; }

#ifdef CHRONOS_ACCELERATE
// Compute neighbouring dot products as an ordinary dense matrix product.
// One column is a shifted query. The data rows are disjoint, so the BLAS
// leading dimensions are always legal. Further passes start one lane group
// later until every possible offset is covered. This avoids creating the
// enormous matrix of overlapping windows.
template<int N, int lanes>
class Products {
    int depth, first=0, stop=0;
    std::vector<float> basis, results;
    static constexpr int limit=(500000/lanes)*lanes;
public:
    Products(const float *q, int w, int n) {
        if (n<120000 || w>2048 || (N==1 ? w<54 : w<12)) return;
        depth=((w+lanes-2)/lanes+1)*lanes;
        basis.resize(depth*lanes*N);
        results.resize(std::min(limit, ((n-w+lanes)/lanes)*lanes)*N);
        for(int h=0;h<N;++h)
            for(int i=0;i<lanes;++i)
                for(int j=0;j<w;++j)
                    basis[(i+j)*lanes*N+h*lanes+i]=q[h*w+j];
    }

    const float *get(const float *x, int n, int start) {
        if (basis.empty()) return nullptr;
        if (start>=stop) {
            // A final incomplete tile is handled by the scalar path.
            const int rows=std::min(limit/depth, (n-start-depth+lanes)/depth);
            if(rows<1) return nullptr;
            first=start;
            stop=first+rows*depth;
            for(int i=0;i<depth;i+=lanes)
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            rows, lanes*N, depth, 1.f, x+first+i, depth,
                            basis.data(), lanes*N, 0.f, results.data()+i*N, depth*N);
        }
        return results.data()+(start-first)*N;
    }
};
#endif


// A small heap avoids writing and reading several hundred thousand bins
// for each reference month. Keep only the best local maximum per stride.
// Equal scores break ties in favor of the earlier start.
class Peaks {
    float *scores;
    int32_t *positions;
    int size=0;
    int keep;
    static inline bool weaker(float a, int i, float b, int j) {
        return a<b || (a==b && i>j);
    }
public:
    Peaks(float *s,int32_t *p,int n):scores(s), positions(p),keep(n) {}
    float limit() const { return size<keep ? -1.e35f : scores[0]; }
    __attribute__((noinline)) void push(float f,int pos) {
        if(size<keep) {
            int k=size++;
            while(k>0) {
                const int parent=(k-1)/2;
                if(!weaker(f,pos,scores[parent],positions[parent]))break;
                scores[k]=scores[parent];positions[k]=positions[parent];
                k=parent;
            }
            scores[k]=f;positions[k]=pos;
            return;
        }
        int k=0;
        for(int child=1;child<size;child=2*k+1) {
            if(child+1<size && weaker(scores[child+1],positions[child+1],scores[child],positions[child]))++child;
            if(!weaker(scores[child],positions[child],f,pos))break;
            scores[k]=scores[child];positions[k]=positions[child];
            k=child;
        }
        scores[k]=f;positions[k]=pos;
    }
    void finish() {
        for(int i=size;i<keep;i++){scores[i]=-1.e35f;positions[i]=-1;}
    }
};

// q is the unit query after multiplying by the (symmetric) metric:
// alpha * centering + D^T D. The reference need not be materialized
// as windows. Prefix updates are in double precision even for long scans.
template<int N, bool limit>
static int scan(const float *__restrict x, int n,
                            const int32_t *__restrict bad,
                            const float *__restrict q, int w, double alpha,
                            int guard, int stride, const double *qenergy,
                            const double *mean, double anchor,
                            float *__restrict peaks,
                            int32_t *__restrict positions, int capacity=0) {
    if (w<3 || w>n || stride<1 || guard<0 || !(alpha>=0)) return -1;
    const int m=n-w+1;
    double sum=0., level=0., delta=0.;
    for(int j=0;j<w;++j) {
        sum+=x[j];
        level+=square(x[j]);
        if(j) delta+=square((double)x[j]-x[j-1]);
    }
    const double iw=1./w;
    double norm[N];
    for (int a=0; a<N; ++a) norm[a]=std::sqrt(qenergy[a]);
    const double bias_weight=anchor*alpha*w;
    // Two rows denote a center and a direction, with three Gram entries
    // [center energy, direction energy, inner product]. The best position
    // on that segment minimizes a scalar quadratic at each valid start.
    const double curvature=N==2?std::max(qenergy[1]+bias_weight*square(mean[1]),1.e-10):1.;
    const double inv=1./curvature;
    const double cross=N==2?qenergy[2]:0.;
    int count=0;
    constexpr int batch=N==1 ? 64 : 32;
#ifdef CHRONOS_ACCELERATE
    Products<N,batch> products(q,w,n);
#endif
    Peaks heap(peaks,positions,capacity);
    int block=0, pick=-1;
    float high=-1.e35f, threshold=-1.e35f;
    for (int start=0;start<m;start+=batch) {
        alignas(64) float fallback[N*batch];
        const int k=std::min(batch,m-start);
        const float *dot=nullptr;
#ifdef CHRONOS_ACCELERATE
        dot=products.get(x,n,start);
#endif
        if(!dot) {
            std::fill_n(fallback,N*batch,0.f);
            if(k==batch) {
                for(int j=0;j<w;j++) {
                    const float *base=x+start+j;
                    for(int a=0;a<N;++a) {
                        const float val=q[a*w+j];
                        for(int i=0;i<batch;++i) fallback[a*batch+i]+=val*base[i];
                    }
                }
            } else {
                for(int j=0;j<w;++j)
                    for(int a=0;a<N;++a)
                        for(int i=0;i<k;++i) fallback[a*batch+i]+=q[a*w+j]*x[start+i+j];
            }
            dot=fallback;
        }
#if defined(__aarch64__)
        if constexpr(limit) {
            if (anchor>=0 && k==batch && start>=guard && start+batch+w+guard<=n
                    && bad[start-guard]==bad[start+batch+w+guard-1]) {
                // In one step update two consecutive windows. Each lane
                // accumulates deltas in exactly the scalar traversal order.
                auto zero=vdupq_n_f64(0.);
                auto sum0=vdupq_n_f64(sum), lvl0=vdupq_n_f64(level), dif0=vdupq_n_f64(delta);
                auto ps=zero,pl=zero,pd=zero;
                uint64x2_t valid_count=vdupq_n_u64(0);
                alignas(64) float all[batch];
                auto checks=vdup_n_f32(-1.e35f);
                auto increment=[](float64x2_t &state,float64x2_t &last,float64x2_t step) {
                    const auto cur=state+vextq_f64(last,step,1);
                    state=cur+step;
                    last=step;
                    return cur;
                };
                auto fetch=[](const float *a){ return vcvt_f64_f32(vld1_f32(a)); };
                for(int i=0;i<batch;i+=2) {
                    const int pos=start+i;
                    auto left=fetch(x+pos), right=fetch(x+pos+w);
                    auto ld=fetch(x+pos+1)-left, rd=right-fetch(x+pos+w-1);
                    auto total=increment(sum0,ps,right-left);
                    auto total2=increment(lvl0,pl,right*right-left*left);
                    auto diff=increment(dif0,pd,rd*rd-ld*ld);
                    auto variation=total2-total*total*iw;
                    auto energy=variation*alpha+diff;
                    auto ok=vcgtq_f64(variation,vdupq_n_f64(w*.04))&vcgtq_f64(energy,vdupq_n_f64(1.e-6));
                    valid_count-=ok;
                    float32x2_t score=vdup_n_f32(-1.e35f);
                    if constexpr (N==2) {
                        auto b=total*iw-mean[0];
                        auto s=energy+qenergy[0]-2*norm[0]*fetch(dot+i)+bias_weight*(b*b);
                        auto z=norm[1]*fetch(dot+batch+i)-cross+b*(bias_weight*mean[1]);
                        auto step=vmaxq_f64(vdupq_n_f64(-1.),vminq_f64(vdupq_n_f64(1.),z*inv));
                        score=vcvt_f32_f64(((2.*z-curvature*step)*step-s)*iw);
                    } else for(int a=0;a<N;++a) {
                        auto bias=total*iw-mean[a];
                        auto s=-(energy+qenergy[a]-2*norm[a]*fetch(dot+a*batch+i)+bias_weight*(bias*bias))*iw;
                        score=vmax_f32(score,vcvt_f32_f64(s));
                    }
                    score=vbsl_f32(vmovn_u64(ok),score,vdup_n_f32(-1.e35f));
                    checks=vmax_f32(score,checks);
                    vst1_f32(all+i,score);
                }
                if(__builtin_expect(vmaxv_f32(checks)>threshold,0)) {
                    for(int i=0;i<batch;++i) {
                        if(all[i]<=threshold)continue;
                        const int group=(start+i)/stride;
                        if(group!=block) {
                            if(pick>=0)heap.push(high,pick);
                            threshold=heap.limit();
                            high=threshold; pick=-1; block=group;
                        }
                        if(all[i]>high){high=all[i];pick=start+i;}
                    }
                }
                count+=vaddvq_u64(valid_count);
                sum=vgetq_lane_f64(sum0,1);
                level=vgetq_lane_f64(lvl0,1);
                delta=vgetq_lane_f64(dif0,1);
                continue;
            }
        }
#endif
        for(int i=0;i<k;++i) {
            const int pos=start+i;
            const double level_var=level-sum*sum*iw;
            const double energy=alpha*level_var+delta;
            const bool valid=pos>=guard && pos+w+guard<=n &&
                         bad[pos+w+guard]==bad[pos-guard] &&
                         level_var>w*0.04 && energy>1.e-6;
            count += int(valid);
            float score=-1.e35f;
            if constexpr (N==2) {
                double b=sum*iw-mean[0];
                double s=energy+qenergy[0]-2*norm[0]*dot[i]+bias_weight*(b*b);
                double z=norm[1]*dot[batch+i]-cross+b*(bias_weight*mean[1]);
                double step=std::clamp(z*inv,-1.,1.);
                score=((2.*z-curvature*step)*step-s)*iw;
            } else for(int a=0;a<N;++a) {
                const float item = anchor<0
                    ? dot[a*batch+i]/std::sqrt((float)std::max(energy,1.e-6))
                    : -(energy+qenergy[a]-2*norm[a]*dot[a*batch+i]+bias_weight*square(sum*iw-mean[a]))*iw;
                score=std::max(score,item);
            }
            if constexpr(limit) {
                if(valid && score>threshold) {
                    const int group=pos/stride;
                    if(group!=block) {
                        if(pick>=0)heap.push(high,pick);
                        threshold=heap.limit();
                        high=threshold;
                        pick=-1;
                        block=group;
                    }
                    if(score>high) { high=score; pick=pos; }
                }
            } else {
                if(valid && score>high) { high=score; pick=pos; }
                if(pos+1==(block+1)*stride || pos==m-1) {
                    peaks[block]=high;
                    positions[block]=pick;
                    ++block;
                    high=-1.e35f;pick=-1;
                }
            }
            if(pos+1<m) {
                const double left=x[pos],right=x[pos+w];
                sum+=right-left;
                level+=square(right)-square(left);
                delta+=square(right-x[pos+w-1])-square(x[pos+1]-left);
            }
        }
    }
    if constexpr(limit) { if(pick>=0)heap.push(high,pick); heap.finish(); }
    return count;
}

// For clean, short audio, also check the two neighbouring fractional
// alignments. Reuse the same rolling variance and validity calculations.
// Each eligible start is counted once, irrespective of the number of fits.
extern "C" int chronos_api_version() { return 2; }

extern "C" int search_variants(const float *x, int n, const int32_t *bad,
                              const float *q, int w, double alpha, int guard,
                              int stride, const double *energies, const double *means,
                              double anchor, float *peaks, int32_t *positions, int variants) {
    if (variants==1)
        return scan<1,false>(x,n,bad,q,w,alpha,guard,stride,energies,means,anchor,peaks,positions);
    if (variants==2 && anchor>=0)
        return scan<2,false>(x,n,bad,q,w,alpha,guard,stride,energies,means,anchor,peaks,positions);
    if (variants==3)
        return scan<3,false>(x,n,bad,q,w,alpha,guard,stride,energies,means,anchor,peaks,positions);
    return -1;
}


// Keep the order of the multiply-adds identical to the generic loop.
template<int R>
static inline void coefficients(const int16_t *__restrict x, int n,
                               const float *__restrict taps,
                               float *__restrict y, int32_t *__restrict bad) {
    int b=0;
    for(int i=0;i<n;++i) {
        b+=(x[i]<-500 || x[i]>500);
        bad[i+1]=b;
    }
    std::fill_n(y,R,0.f);
    std::fill_n(y+n-R,R,0.f);
    if(!b) {
        for(int i=R;i<n-R;++i) {
            float s=taps[0]*x[i-R];
            #pragma clang loop unroll(full)
            for(int j=1;j<=2*R;++j)s+=taps[j]*x[i+j-R];
            y[i]=s;
        }
    } else {
        for(int i=R;i<n-R;++i) {
            float s=taps[0]*x[i-R];
            #pragma clang loop unroll(full)
            for(int j=1;j<=2*R;++j)s+=taps[j]*x[i+j-R];
            y[i]=bad[i+R+1]==bad[i-R]?s:0.f;
        }
    }
}

// Smooth the original mHz bins in one pass. Consumers exclude every window
// that reaches a masked second or the edges of the convolution.
extern "C" int prepare_fir(const int16_t *__restrict src, int n,
                           const float *__restrict taps, int radius,
                           float *__restrict values, int32_t *__restrict bad) {
    if (radius < 1 || radius > 24 || n < 2*radius+1) return -1;
    bad[0]=0;
    if(radius==1){coefficients<1>(src,n,taps,values,bad);return 0;}
    if(radius==2){coefficients<2>(src,n,taps,values,bad);return 0;}
    if(radius==4){coefficients<4>(src,n,taps,values,bad);return 0;}
    if(radius==6){coefficients<6>(src,n,taps,values,bad);return 0;}
    bad[0] = 0;
    for (int i=0; i<n; ++i) {
        const int x=src[i];
        bad[i+1]=bad[i]+(int)(x < -500 || x > 500);
        values[i]=0.f;
    }
    const int end=n-radius;
    // Block the convolution so all active data fits in L1.
    for (int i=radius; i<end; i+=1024) {
        const int m=std::min(end,i+1024);
        for (int k=-radius; k<=radius; ++k) {
            const float coefficient=taps[k+radius];
            for(int j=i;j<m;++j) values[j]+=coefficient*src[j+k];
        }
    }
    for (int i=radius; i<end; ++i) {
        if(bad[i+radius+1]!=bad[i-radius]) values[i]=0;
    }
    return 0;
}

extern "C" int search_top(const float *x, int n, const int32_t *bad,
                         const float *q, int w, double alpha, int guard,
                         int stride, const double *energies, const double *means,
                         double anchor, float *peaks, int32_t *positions, int variants,int capacity) {
    if (capacity<=0 || capacity>1000000)return -1;
    if (variants==1)
        return scan<1,true>(x,n,bad,q,w,alpha,guard,stride,energies,means,anchor,peaks,positions,capacity);
    if (variants==2 && anchor>=0)
        return scan<2,true>(x,n,bad,q,w,alpha,guard,stride,energies,means,anchor,peaks,positions,capacity);
    if (variants==3)
        return scan<3,true>(x,n,bad,q,w,alpha,guard,stride,energies,means,anchor,peaks,positions,capacity);
    return -1;
}
