// Optional Apple GPU implementation of the absolute-distance search.
// Every valid alignment is tested. The GPU screens blocks of 32 and
// the CPU scores surviving positions directly in double precision.
// No files, dates or device-specific media information are inputs.
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <vector>

namespace {
constexpr unsigned MAX_W = 900;
constexpr unsigned MAX_N = 2'700'000;
constexpr const char *shader =
#include "lookup.metal.h"
;

struct Params {
    uint32_t m, w, radius, guard;
    float alpha, anchor, spread, curve, offset, dmean;
};
struct Report {float peak; uint32_t count;};
using Pipeline = id<MTLComputePipelineState>;
using Buffer = id<MTLBuffer>;

struct Tile {
    Buffer input, values, scores, groups, basis;
    Tile(id<MTLDevice> gpu) {
        // Leave an extra guard at the right for the final partial matrix.
        const unsigned n = MAX_N+160;
        const auto mode = MTLResourceStorageModeShared;
        input = [gpu newBufferWithLength:2*n options:mode|MTLResourceCPUCacheModeWriteCombined];
        values = [gpu newBufferWithLength:4*n options:mode];
        scores = [gpu newBufferWithLength:4*n options:mode];
        groups = [gpu newBufferWithLength:8*(n/32+1) options:mode];
        basis = [gpu newBufferWithLength:32*(MAX_W+16) options:mode];
    }
    bool ready() const { return input && values && scores && groups && basis; }
    void clear() {
        // These are the only pooled buffers influenced by a user's query.
        std::memset(scores.contents, 0, scores.length);
        std::memset(groups.contents, 0, groups.length);
        std::memset(basis.contents, 0, basis.length);
    }
};

struct Engine {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    Pipeline prep;
    std::mutex lock;
    std::map<unsigned,Pipeline> programs;
    std::vector<std::unique_ptr<Tile>> free;

    Engine() {
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu || ![gpu supportsFamily:MTLGPUFamilyApple7]) return;
        queue = [gpu newCommandQueue];
        auto options = [MTLCompileOptions new];
        lib = [gpu newLibraryWithSource:[NSString stringWithUTF8String:shader]
                               options:options error:nil];
        if (!lib) return;
        auto fn = [lib newFunctionWithName:@"prepare"];
        if (fn) prep = [gpu newComputePipelineStateWithFunction:fn error:nil];
    }

    Pipeline program(unsigned w, bool flexible) {
        std::lock_guard<std::mutex> g(lock);
        const unsigned key = w*2+flexible;
        auto it = programs.find(key);
        if (it != programs.end()) return it->second;
        if (!prep || !queue) return nil;
        auto values = [MTLFunctionConstantValues new];
        [values setConstantValue:&w type:MTLDataTypeUInt atIndex:1];
        [values setConstantValue:&flexible type:MTLDataTypeBool atIndex:2];
        NSString *name = (w>=64 && !flexible) ? @"matrixscore" : @"windows";
        auto fn = [lib newFunctionWithName:name constantValues:values error:nil];
        if (!fn) return nil;
        auto p = [gpu newComputePipelineStateWithFunction:fn error:nil];
        if (!p || p.threadExecutionWidth!=32 || p.maxTotalThreadsPerThreadgroup<128) return nil;
        if (programs.size()>=24) programs.erase(programs.begin());
        programs[key] = p;
        return p;
    }

    std::unique_ptr<Tile> take() {
        std::lock_guard<std::mutex> g(lock);
        if (free.empty()) return std::make_unique<Tile>(gpu);
        auto t=std::move(free.back());
        free.pop_back();
        return t;
    }

    void release(std::unique_ptr<Tile> t) {
        std::lock_guard<std::mutex> g(lock);
        if (free.size()<4) free.push_back(std::move(t));
    }

    void clear() {
        std::lock_guard<std::mutex> g(lock);
        for (auto &t:free) t->clear();
    }
};

Engine &engine() {
    static Engine dev;
    return dev;
}

static void dispatch(id<MTLComputeCommandEncoder> e, unsigned n) {
    [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [e endEncoding];
}

struct Item {
    double y;
    int pos;
    bool operator<(const Item &o) const {
        return y>o.y || (y==o.y && pos<o.pos);
    }
};

int gather(const Tile &tile, unsigned m, unsigned w, unsigned guard, unsigned stride,
           double alpha, double anchor, double curve, double dmean, const double *q,
           int cap, float *out, int *pos, float *windows) {
    const auto *values = static_cast<const float *>(tile.values.contents);
    const auto *scores = static_cast<const float *>(tile.scores.contents);
    const auto *blocks = static_cast<const Report *>(tile.groups.contents);
    std::priority_queue<Item> heap;
    int count=0, cursor=-1;
    unsigned evaluated=0;
    Item peak={-1.e35,-1};
    double floor=-1.e34;
    float bound=-1.e34f;
    auto accept=[&](){
        if (peak.pos<0) return;
        if ((int)heap.size()==cap) heap.pop();
        heap.push(peak);
        if ((int)heap.size()==cap) floor=heap.top().y;
        // The shader already leaves extra room for floating point error.
        bound=float(floor-.0001*(1.-floor));
    };
    for (unsigned b=0;b<(m+31)/32;b++) {
        Report block=blocks[b];
        bool check=block.count>255;
        if (!check) {
            count+=block.count;
            if (block.peak<bound) continue;
        }
        for (unsigned j=b*32;j<std::min(m,b*32+32);j++) {
            const float *x=values+j;
            if (check) {
                // Very flat references can be close to the 0.2 mHz gate.
                // Recheck the entire group, independent of the top-k heap.
                bool bad=false;
                double u=0.,v=0.;
                for (unsigned l=0;l<w;l++) {
                    double a=x[l]; bad|=a>1000; u+=a; v+=a*a;
                }
                if (bad || v-u*u/w<=.04*w) continue;
                count++;
            } else if (scores[j]<bound) continue;
            const int id=(j+guard)/stride;
            if (id!=cursor) {
                accept();
                cursor=id;
                peak={floor,-1};
            }
            if (!check && scores[j]<bound) continue;
            double sum=0., energy=0., delta=0., proj=0.;
            double prev=x[0]-q[0];
            for (unsigned l=0;l<w;l++) {
                double a=x[l]-q[2*l], d=a-prev;
                sum+=a; energy+=a*a; delta+=d*d;
                proj+=a*q[2*l+1];
                prev=a;
            }
            const double avg=sum/w;
            double z=alpha*(energy/w+(anchor-1)*avg*avg)+delta/w;
            if (curve>0.) {
                double d=proj/w+alpha*anchor*avg*dmean;
                double h=std::clamp(d/curve,-1.,1.);
                z-=(2*d-curve*h)*h;
            }
            // An unusually repetitive block can defeat screening.
            // Let the vectorized CPU implementation take over.
            if (++evaluated>std::max(32000u,m/20)) return -2;
            if (-z>peak.y) peak={-z,(int)j};
        }
    }
    accept();
    for (int k=(int)heap.size()-1;k>=0;k--) {
        Item a=heap.top(); heap.pop();
        out[k]=float(a.y);
        pos[k]=a.pos+guard;
        std::memcpy(windows+k*w,values+a.pos,w*sizeof(float));
    }
    return count;
}

int compute(const int16_t *src, unsigned n, const float *taps,
            unsigned radius, unsigned guard, unsigned stride,
            const double *q, unsigned w, double alpha, double anchor,
            double curve, double dmean, int cap, float *out, int *pos, float *windows) {
    if (w<3 || w>MAX_W || n>MAX_N || radius<1 || guard<radius || guard>32 ||
        n<w+guard*2 || !stride || cap<1 || cap>512 || (curve>0 && w>64)) return -1;

    auto &dev=engine();
    Pipeline pipe=dev.program(w,curve>0.);
    if (!pipe) return -1;
    auto tile=dev.take();
    if (!tile->ready()) return -1;
    const unsigned m=n-2*guard-w+1;
    const bool tiled=!curve && w>=64;
    std::memcpy(tile->input.contents,src,2*n);
    Params p={m,w,radius,guard,(float)alpha,(float)anchor,0.f,(float)curve,0.f,(float)dmean};
    double avg=0.;
    for (unsigned i=0;i<w;i++) avg+=q[2*i];
    avg/=w;
    p.offset=float(avg);
    auto *basis=static_cast<float *>(tile->basis.contents);
    const unsigned depth=(w+14)/8*8;
    if (tiled) {
        std::fill_n(basis,depth*8,0.f);
        std::fill_n(static_cast<float *>(tile->values.contents)+n-2*guard,144,0.f);
    } else {
        std::copy_n(q,2*w,basis);
    }
    // The dual is (alpha * centering + D^T D) q. D takes first
    // differences. The constant level penalty is accounted for separately.
    double E=0;
    for (unsigned i=0;i<w;i++) {
        double x=q[2*i];
        double d=alpha*(x-avg);
        if (i) d+=x-q[2*i-2];
        if (i+1<w) d+=x-q[2*i+2];
        E+=d*(x-avg);
        if (tiled) for (int k=0;k<8;k++) basis[(i+k)*8+k]=float(d);
    }
    p.spread=float(E/w);
    auto cmd=[dev.queue commandBuffer];
    auto e=[cmd computeCommandEncoder];
    if (!e) return -1;
    [e setComputePipelineState:dev.prep];
    [e setBuffer:tile->input offset:0 atIndex:0];
    [e setBuffer:tile->values offset:0 atIndex:1];
    [e setBytes:taps length:(2*radius+1)*4 atIndex:2];
    [e setBytes:&p length:sizeof(p) atIndex:3];
    dispatch(e,n-2*guard);
    e=[cmd computeCommandEncoder];
    if (!e) return -1;
    [e setComputePipelineState:pipe];
    [e setBuffer:tile->values offset:0 atIndex:0];
    [e setBuffer:tile->scores offset:0 atIndex:1];
    [e setBuffer:tile->groups offset:0 atIndex:2];
    [e setBuffer:tile->basis offset:0 atIndex:3];
    [e setBytes:&p length:sizeof(p) atIndex:4];
    dispatch(e,tiled ? (m+63)/64*32 : (m+31)/32*32);
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status!=MTLCommandBufferStatusCompleted) return -1;
    int count=gather(*tile,m,w,guard,stride,alpha,anchor,curve,dmean,q,cap,out,pos,windows);
    dev.release(std::move(tile));
    return count;
}
} // namespace

extern "C" int chronos_metal_version() { return 1; }

extern "C" int chronos_metal_ready() {
    @autoreleasepool {
        @try {
            try { return engine().program(24,true) && engine().program(96,false); }
            catch (...) { return 0; }
        } @catch (NSException *) { return 0; }
    }
}

extern "C" void chronos_metal_clear() {
    @autoreleasepool { engine().clear(); }
}

extern "C" int chronos_metal_block(const int16_t *src, unsigned n, const float *taps,
               unsigned radius, unsigned guard, unsigned stride,
               const double *q, unsigned w, double alpha, double anchor,
               double curve, double dmean, int cap, float *out, int *pos, float *windows) {
    @autoreleasepool {
        @try {
            try {
                return compute(src,n,taps,radius,guard,stride,q,w,alpha,anchor,
                               curve,dmean,cap,out,pos,windows);
            } catch (...) { return -1; }
        } @catch (NSException *) { return -1; }
    }
}
