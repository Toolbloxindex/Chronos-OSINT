// Unpack signed four-bit differences with a sparse list of exceptions.
// The prefix sum wraps modulo 65536, preserving jumps into missing blocks.
#include <cstdint>
#include <algorithm>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
extern "C" int expand_delta(const uint8_t *__restrict src, int n,
                            const uint32_t *__restrict indices, const int16_t *__restrict extra,
                            int exceptions, int16_t *__restrict out) {
    if (n<2 || n%2 || exceptions<0 || exceptions>n) return -1;
    for(int i=0;i<n/2;++i){
        int x=src[i];
        out[i*2] = ((x & 15)^8)-8;
        out[i*2+1] = ((x >> 4)^8)-8;
    }
    for(int i=0;i<exceptions;++i) {
        if(indices[i]>=uint32_t(n)) return -1;
        out[indices[i]]=extra[i];
    }
    int j=0;
    uint16_t carry=0;
#ifdef __ARM_NEON
    int16x8_t prefix=vdupq_n_s16(0),zero=prefix;
    for(;j<=n-8;j+=8) {
        int16x8_t v=vld1q_s16(out+j);
        v=vaddq_s16(v,vextq_s16(zero,v,7));
        v=vaddq_s16(v,vextq_s16(zero,v,6));
        v=vaddq_s16(v,vextq_s16(zero,v,4));
        v=vaddq_s16(v,prefix);
        vst1q_s16(out+j,v);
        prefix=vdupq_laneq_s16(v,7);
    }
    carry=uint16_t(vgetq_lane_s16(prefix,0));
#endif
    for(;j<n;++j) {
        carry+=out[j];
        out[j]=static_cast<int16_t>(carry);
    }
    return 0;
}
