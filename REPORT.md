# Can you hear the time in a crowded pub?

I kept wondering how much of a recording I could throw away and still find the time. A minute? Fifteen seconds? There’s a useful way to test this. Cut a recording in two, search each half separately and see whether the gap between the answers is the length of the first piece.

I tried it with [The Mole Trap Public House](https://archive.org/details/aporee_39464_45112). Toby Cottrell recorded it on a Samsung S6 Edge in England. [Listen to the first three minutes](https://www.tomdco.com/projects/chronos#recording). People are talking for most of it. I picked this recording because the first search had worked, so it was a good way to check consistency.

## Two searches, one cut

I made two WAV files with fresh headers. Each search covered all four European grids in the research archive. I gave Chronos no date, country or information about the cut.

| Piece of the original | Estimated start in Great Britain on 12 March 2018 |
| --- | ---: |
| First 180 seconds | 12:48:53 UTC |
| Remaining 148 seconds | 12:51:53 UTC |

The estimates are exactly 180 seconds apart. That was the part I found convincing. The archive entry lists 12:55, and I have no independent clock for when Toby pressed record. I can check the day and the spacing. I can’t vouch for the exact start second.

![Measured hum from The Mole Trap against the historical grid trace](docs/pub-reading.png)

Then I kept cutting. Two of three 90-second pieces pointed back to the same start. All five one-minute pieces and all ten 30-second pieces came back blank. A minute of the very same conversation had too little signal for a reliable reading.

## Where the signal comes from

In Britain the grid runs close to 50 Hz. The small variations over time are what make a search possible. A microphone can pick up several multiples of that frequency. If speech obscures one of them, another can still carry the pattern. Some phones filter them all out.

A camera offers a second way in. Electric lights can change brightness quickly enough for different rows of a frame to see slightly different light. Motion, exposure changes and the way a lamp is powered all affect how much of that variation survives.

I built a [24-second pendulum film](https://www.tomdco.com/projects/chronos#demo) using measurements from the Irish grid. I could check the result against the precise interval I put in. That makes it useful for finding bugs in the decoder. I wouldn’t use it to predict how well Chronos works on someone’s phone.

## What held up in testing

On 88 microphone recordings with known hum, a one-minute search landed within five seconds on 31 recordings. Two minutes got 73. A third minute added just two more. In that group I’d start with two minutes.

With four stationary study phones, 12 of 32 fifteen-second excerpts matched within five seconds. Those excerpts share four scenes and a five-day archive. A longer search gives unrelated patterns more chances to resemble the recording.

I also mixed crowd recordings into those 88 microphone files. At equal average power, 55 of the two-minute excerpts still matched within five seconds. With the crowd 6 dB louder, 35 did. A software mix can’t reproduce what a phone’s microphone and noise suppression do in a real room.

[Evaluation methods and known errors](EVALUATION.md) · [Test counts](web/benchmarks.csv) · [Recording and data credits](SOURCES.md)

## Everyday media

I searched the wider European archive again with the ordinary recordings. Seven fixed-camera clips agreed with the labeled grid and month. Three of 14 stationary phone clips, three of 23 walks and three of 24 soundscapes did too. Chronos withheld a time for all 33 public iPhone videos.

If I were checking a clip from my own camera roll, I’d look for the original file and a couple of minutes without a cut. If the search still comes back blank, I’d look for another recording of the same event. Narrowing the date until something fits makes it too easy to fool yourself.
