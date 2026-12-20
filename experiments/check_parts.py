"""Check timing consistency across separate pieces of a PCM WAV recording.

The missing portion at the end of a partial second is ignored. Every piece
gets a new WAV header. Neither its offset nor any earlier estimate goes into
the next search. The last column is calculated only after the search.
This diagnostic does not automatically accept an inconclusive reading.
"""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import wave

import instrument


def pieces(path, seconds, keep_tail):
    with wave.open(str(path), 'rb') as src, tempfile.TemporaryDirectory() as work:
        rate = src.getframerate()
        channels = src.getnchannels()
        width = src.getsampwidth()
        out = Path(work)/'piece.wav'
        remaining = src.getnframes()//rate
        start = 0
        while remaining >= seconds or (keep_tail and remaining >= 8):
            length = min(seconds,remaining)
            with wave.open(str(out), 'wb') as cut:
                cut.setparams((channels,width,rate,0,'NONE','not compressed'))
                for _ in range(length):
                    samples = src.readframes(rate)
                    if len(samples) != rate*channels*width:
                        raise ValueError('Incomplete PCM audio.')
                    cut.writeframesraw(samples)
            yield start,length,out
            remaining -= length
            start += length


def evaluate(path, root, seconds=180, keep_tail=True):
    for start,length,part in pieces(path,seconds,keep_tail):
        result = instrument.analyze(part,dict(grid='eu',mode='audio',seconds=length),root)
        decision = result['decision']
        answer = decision.get('candidate_start_utc')
        if not answer:
            yield start,length,'—','withheld','—'
            continue
        implied = datetime.fromisoformat(answer)-timedelta(seconds=start)
        yield start,length,decision['grid'],answer,implied.strftime('%Y-%m-%dT%H:%M:%SZ')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--root',type=Path,required=True,help='Full European reference volume')
    parser.add_argument('--seconds',type=int,default=180)
    parser.add_argument('--whole-only',action='store_true',help='Skip incomplete final windows')
    args = parser.parse_args()
    if not 8 <= args.seconds <= 900:
        parser.error('Choose an excerpt length from 8 to 900 seconds.')
    print('offset_s','duration_s','grid','piece_utc','implied_file_utc',sep='\t')
    for row in evaluate(args.recording,args.root,args.seconds,not args.whole_only):
        print(*row,sep='\t',flush=True)
