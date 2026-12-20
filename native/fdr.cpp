// Optional, standalone reader for UCD's FNET .txt records. This is used by
// the offline reference preparation tool only. No path or network I/O.
#include <cstdint>
#include <cstring>

namespace {
int digits(const char *&p, const char *end) {
    while (p<end && (*p==' ' || *p=='\t')) ++p;
    const char *start=p;
    int x=0;
    while (p<end && *p>='0' && *p<='9') {
        if (x>=10000000) return -1;
        x=x*10+(*p++-'0');
    }
    return p==start ? -1 : x;
}

bool skip(const char *&p, const char *stop, int &meta) {
    while (p<stop && (*p==' ' || *p=='\t')) ++p;
    const char* b=p;
    while (p<stop && *p!=' ' && *p!='\t') ++p;
    if (p==b || p==stop) return false;
    // The third sample of the minute reports the number of satellites.
    // The other first-frequency values are neither read nor stored.
    meta=(p-b<=2 ? digits(b,p) : -1);
    return true;
}
}

// Return the count of valid measurement rows. All output arrays have room
// for 'capacity' items. Truncated or invalid records never become samples.
extern "C" int parse_fdr(const char *p, int length, int capacity,
                         int32_t *date, int32_t *sample, int16_t *value,
                         int8_t *status, int32_t *unit) {
    if (length<1 || capacity<1) return -1;
    const char *end=p+length;
    int n=0;
    while (p<end) {
        const auto next=static_cast<const char*>(std::memchr(p,'\n',end-p));
        const char *stop=next ? next : end;
        const char *q=p;
        p=next ? next+1 : end;
        const int id=digits(q,stop), day=digits(q,stop);
        const int clock=digits(q,stop), tick=digits(q,stop);
        if (id<=0 || day<10000 || day>123199 || clock<0 || clock>=240000 ||
            clock%100>=60 || clock/100%100>=60 || tick<1 || tick>10) continue;
        int meta=-1;
        if (!skip(q,stop,meta)) continue;
        const int whole=digits(q,stop);
        if ((whole!=49 && whole!=50) || q==stop || *q++!='.' ||
            stop-q<5 || q[4]!=' ') continue;
        const char *start=q;
        int part=digits(q,stop);
        if (q-start!=4 || part<0) continue;
        int freq=part+(whole-50)*10000;
        const int volts=digits(q,stop);
        if (freq < -5000 || freq>5000 || volts<160 || volts>280) continue;
        const int secs=clock/10000*3600+clock/100%100*60+clock%100;
        if (n>=capacity) return -1;
        unit[n]=id;
        date[n]=day;
        sample[n]=secs*10+tick-1;
        value[n]=static_cast<int16_t>(freq);
        status[n]=static_cast<int8_t>(tick==3 && secs%60==0 && meta>=0 && meta<=60 ? meta : -1);
        ++n;
    }
    return n;
}
