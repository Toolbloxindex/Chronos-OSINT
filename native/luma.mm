// Optional macOS decoder for a single anonymous local movie. No player,
// output surface or remote data references. Return only frame times and
// 32 x 64 brightness averages. Any error requests the FFmpeg fallback.
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

// libavutil and AVFoundation define different AVMediaType names.
#define AVMediaType FFmpegMediaType
extern "C" {
#include <libswscale/swscale.h>
#include <libavutil/pixfmt.h>
#include <libavutil/log.h>
}
#undef AVMediaType
#include <cmath>
#include <cstdio>
#include <vector>
#include <unistd.h>
#include <sys/stat.h>

static constexpr int columns = 32, rows = 64;
struct Sample {
    double seconds;
    uint16_t luma[columns * rows];
};
static_assert(sizeof(Sample) == 4104);

static int capture(int argc, char **argv) {
    if (argc != 8) return 8;
    const int fd=atoi(argv[1]);
    const int offset=atoi(argv[2]), duration=atoi(argv[3]);
    const int width=atoi(argv[4]), height=atoi(argv[5]);
    const int bits=atoi(argv[6]);
    const bool full=atoi(argv[7])!=0;
    struct stat status;
    if(fd<3 || fstat(fd,&status)!=0 || !S_ISREG(status.st_mode)
       || offset<0 || offset>=86400 || duration<1 || duration>900
       || width<64 || height<64 || width>8192 || height>8192
       || width*height>34000000 || (bits!=8 && bits!=10))return 9;
    char signature[4];
    if(pread(fd,signature,4,4)!=4 || memcmp(signature,"ftyp",4)!=0
         || lseek(fd,0,SEEK_SET)<0)return 9;
    av_log_set_level(AV_LOG_QUIET);
    NSString *path=[NSString stringWithFormat:@"/dev/fd/%d",fd];
    NSURL *url=[NSURL fileURLWithPath:path];
    NSDictionary *options = @{AVURLAssetReferenceRestrictionsKey:@(AVAssetReferenceRestrictionForbidAll),
         AVURLAssetShouldSupportAliasDataReferencesKey:@NO,
         AVURLAssetOverrideMIMETypeKey:@"video/mp4"};
    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:options];
    NSArray<AVAssetTrack *> *list=[asset tracksWithMediaType:AVMediaTypeVideo];
    if(list.count!=1)return 2;
    AVAssetTrack *track=[list firstObject];
    if(!track || !CMTIME_IS_NUMERIC(track.timeRange.start)
       || CMTimeCompare(track.timeRange.start,kCMTimeZero)!=0)return 2;
    NSError *issue=nil;
    AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:&issue];
    if (!reader) return 3;
    OSType fmt = bits==10 ? (full ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange :
                                   kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange) :
                            (full ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange :
                                   kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
    NSDictionary *settings=@{(id)kCVPixelBufferPixelFormatTypeKey:@(fmt)};
    AVAssetReaderTrackOutput *output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:settings];
    output.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:output])return 4;
    [reader addOutput:output];
    // The first sample of a trimmed track may have a clipped timestamp.
    // Ask for an earlier start so this sample cannot enter the excerpt.
    const int skip=offset>0 ? 1 : 0;
    reader.timeRange=CMTimeRangeMake(CMTimeMake(offset-skip,1),CMTimeMake(duration+skip,1));
    if (![reader startReading]) return 5;
    SwsContext *sws=sws_getContext(width,height,bits==8?AV_PIX_FMT_GRAY8:AV_PIX_FMT_GRAY10LE,
                                   columns,rows,AV_PIX_FMT_GRAY16LE,SWS_AREA,nullptr,nullptr,nullptr);
    if (!sws)return 10;
    std::vector<uint16_t> plane(bits==10?width*height+64:0);
    int count=0;
    double end=-1.,last=-2.;
    Sample frame{};
    while(count < 54000) {
        @autoreleasepool {
            CMSampleBufferRef s=[output copyNextSampleBuffer];
            if (!s) break;
            auto pts=CMSampleBufferGetPresentationTimeStamp(s);
            if(!CMTIME_IS_NUMERIC(pts)) return 11;
            if(pts.timescale<=0 || pts.epoch!=0)return 11;
            double instant=(double(pts.value)-double(offset)*pts.timescale)/pts.timescale;
            if(instant<0 || instant>=duration) {CFRelease(s); continue;}
            if(instant<=end) return 11;
            frame.seconds=instant;
            end=instant;
            auto px=CMSampleBufferGetImageBuffer(s);
            if (!px || CVPixelBufferGetPlaneCount(px)<1 || CVPixelBufferGetPixelFormatType(px)!=fmt
                || CVPixelBufferGetWidthOfPlane(px,0)!=width
                || CVPixelBufferGetHeightOfPlane(px,0)!=height) return 6;
            if (CVPixelBufferLockBaseAddress(px,kCVPixelBufferLock_ReadOnly)!=kCVReturnSuccess)return 7;
            auto source=(const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(px,0);
            int stride=(int)CVPixelBufferGetBytesPerRowOfPlane(px,0);
            if(!source || stride<width*(bits==10?2:1))return 7;
            if(bits==10) {
                for(int y=0;y<height;y++) {
                    const uint16_t *src=reinterpret_cast<const uint16_t *>(source+y*stride);
                    for(int x=0;x<width;x++) plane[y*width+x]=src[x]>>6;
                }
                source=(const uint8_t *)plane.data();
                stride=width*2;
            }
            const uint8_t *input[4]={source};
            uint8_t *out[4]={(uint8_t *)frame.luma};
            int inStride[4]={stride}, outStride[4]={columns*2};
            int h=sws_scale(sws,input,inStride,0,height,out,outStride);
            CVPixelBufferUnlockBaseAddress(px,kCVPixelBufferLock_ReadOnly);
            CFRelease(s);
            if(h!=rows || fwrite(&frame,sizeof(frame),1,stdout)!=1) return 12;
            ++count;
            if(end-last>1.5) {
                fprintf(stderr,"pts_time:%.4f\n",end);
                last=end;
            }
        }
    }
    sws_freeContext(sws);
    return reader.status==AVAssetReaderStatusCompleted && count>=2 && fflush(stdout)==0 ? 0 : 13;
}
int main(int argc,char **argv) {
    @autoreleasepool {
        @try {return capture(argc,argv);}
        @catch(NSException *exception){return 14;}
    }
}
