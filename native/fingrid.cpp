// Offline importer only. Daily Fingrid records use the Finland civil
// clock. The Python caller resolves clock transitions after deduplication.
#include <cstdint>
#include <cstring>

namespace {
int part(const char* x, unsigned len) {
    int value=0;
    for (unsigned j=0;j<len;++j) {
        if (x[j]<'0' || x[j]>'9') return -1;
        value=10*value+(x[j]-'0');
    }
    return value;
}
constexpr int32_t empty=-2147483647;
constexpr int32_t conflict=-2147483646;
}

// Value units 10 microhertz. Output is a flat array indexed in tenths
// of one second from the first local midnight. No files are opened here.
extern "C" int fingrid_read(const char* bytes,int length,int year,int month,int days,
                            int32_t* ticks,int capacity,int64_t* stats) {
    if (length<0 || days<28 || days>31 || capacity!=days*864000) return -1;
    const char* p=bytes;
    const char* end=p+length;
    while (p<end) {
        const char* mark=static_cast<const char*>(std::memchr(p,'\n',end-p));
        const char* stop=mark?mark:end;
        const char* x=p;
        p=mark?mark+1:end;
        if (stop>x && stop[-1]=='\r') --stop;
        if (stop-x<1) continue;
        ++stats[0];
        if (stop-x<26 || x[4]!='-' || x[7]!='-' || x[10]!=' ' ||
            x[13]!=':' || x[16]!=':' || x[19]!='.' || x[23]!=',') {
            ++stats[1];continue;
        }
        const int day=part(x+8,2),hour=part(x+11,2),minute=part(x+14,2);
        const int second=part(x+17,2),tenth=part(x+20,1);
        if (part(x,4)!=year || part(x+5,2)!=month || day<1 || day>days ||
            hour<0 || hour>23 || minute<0 || minute>59 || second<0 || second>59 ||
            tenth<0 || x[21]!='0' || x[22]!='0') {++stats[2];continue;}
        const int whole=part(x+24,2);
        int frac=0;
        if (stop-x>26) {
            if (x[26]!='.' || stop-x<28 || stop-x>36) {++stats[3];continue;}
            unsigned digits=0;
            bool valid=true;
            for (const char* q=x+27;q<stop;++q,++digits) {
                if (*q<'0' || *q>'9') {valid=false;break;}
                if (digits<5) frac=frac*10+(*q-'0');
                else if (digits==5 && *q>='5') ++frac;
            }
            if (!valid) {++stats[3];continue;}
            while(digits++<5) frac*=10;
        }
        const int value=(whole-50)*100000+frac;
        if (value < -50000 || value>50000) {++stats[3];continue;}
        const int index=((((day-1)*24+hour)*60+minute)*60+second)*10+tenth;
        int32_t &prev=ticks[index];
        if (prev==empty) {prev=value;++stats[4];}
        else if (prev!=value) {prev=conflict;++stats[6];}
        else ++stats[5];
    }
    return 0;
}
