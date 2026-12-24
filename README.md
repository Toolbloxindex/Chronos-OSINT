# Chronos

**Estimate when a recording started from electrical hum and light flicker.** Chronos follows tiny changes in the frequency of the power grid and searches historical measurements for the same pattern. The analysis runs on your computer.

[Download Chronos](https://github.com/Toolbloxindex/Chronos-OSINT/releases/latest) · [Watch the demo](https://www.tomdco.com/projects/chronos#demo) · [Explore the field tests](https://toolbloxindex.github.io/Chronos-OSINT/) · [Read the report](REPORT.md)

![Chronos showing the spectrum of a calibration signal, search controls and monthly grid coverage](docs/analyzer.png)

*The screenshot shows the research archive. The download includes four months of measurements so you can run the examples offline. [Build a larger archive](docs/reference.md) from public data.*

## Two files to try

[![A camera view of a person walking past an orange wall alongside the waveform of the recording from The Mole Trap pub](docs/examples.png)](https://www.tomdco.com/projects/chronos#demo)

### Light on a wall · 90 seconds

[Watch the 90-second clip](https://www.tomdco.com/videos/chronos/vigo.mp4) · [Download MP4](https://raw.githubusercontent.com/Toolbloxindex/Chronos-OSINT/main/examples/vigo.mp4) · [Original recording](https://doi.org/10.5281/zenodo.3549379)

For about a minute, the camera sees an orange wall and a stool. Then someone walks past. We removed the audio track so the only timing evidence comes from changes in the light. The 90-second clip gave **8 May 2019 at 18:05:05 UTC**, about 15 seconds later than the camera’s filename time. This is a worked example with an approximate clock.

![Chronos tracing the electrical grid from changes in light in a silent recording](docs/light-reading.png)

*Video and still from the [ENF Moving Video Database](https://doi.org/10.5281/zenodo.3549379) by Samuel Fernández-Menduiña and Fernando Pérez-González, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The first 90 seconds were resized and muted.*

### The Mole Trap pub · 3 minutes

[Download the three-minute WAV](https://raw.githubusercontent.com/Toolbloxindex/Chronos-OSINT/main/examples/pub.wav) · [Listen to the original recording](https://archive.org/details/aporee_39464_45112)

Toby Cottrell recorded a conversation on a Samsung S6 Edge in an English pub. Chronos placed the first three minutes at **12 March 2018, 12:48:53 UTC**. A separate search on the next 148 seconds placed that piece exactly three minutes later. The date agrees with the contributor’s record. The exact second is unverified.

![Chronos comparing the pub audio in orange with the British grid in black](docs/pub-reading.png)

## Run it locally

Tested on macOS with Python 3.11 or newer, FFmpeg and ffprobe on the path. With Homebrew, `brew install python ffmpeg pkg-config` provides the main tools. Setup installs dependencies in `.venv` and builds optional native helpers when available.

Download [Chronos.zip](https://github.com/Toolbloxindex/Chronos-OSINT/releases/latest/download/Chronos.zip) and unzip it. Open Terminal in the extracted `Chronos` folder, run `./setup.sh` once, then `./chronos start`. Both examples and their reference measurements are included.

To install from the repository instead, run these commands.

```sh
git clone https://github.com/Toolbloxindex/Chronos-OSINT.git
cd Chronos-OSINT
./setup.sh
./chronos start
```

Open [the analyzer](http://127.0.0.1:8787/) and select **Try an example**. Both players use the files in this repository. Use `./chronos stop` to stop the service. You can also run the searches from a terminal.

```sh
./chronos --example film --data examples/mini.grid
./chronos --example pub --data examples/mini.grid
```

### Your own recordings

1. Open **Coverage**. Check the region and month first. The starter archive has Ireland in July 2015, Great Britain in March 2018 and March 2025, and continental Europe in May 2019. A missing reference can produce a plausible wrong date.
2. Drop in the original file. Try **Auto** and two or three uninterrupted minutes with original sound and steady electric light. Use **Custom excerpt** to avoid cuts.
3. Choose **Analyze recording**. Inspect the curves and competing matches. **Save report** exports printable HTML, a CSV comparison or diagnostic JSON.

The browser sends the recording to a local service bound to this computer. The matcher uses signal measurements and elapsed media time. It receives no file path, creation date or location tags. No cloud API is needed.

An estimate refers to the start of the supplied file. Recorder drift, local grid variation, trimming or replaced audio can shift the result by seconds or more. A match cannot establish authenticity. A rejected candidate in a diagnostic export is unsuitable for dating a clip.

[User guide](docs/guide.md) · [Reference archives](docs/reference.md) · [Development and testing](docs/development.md) · [Sources and terms](SOURCES.md)

Supported by National Energy SO Open Data.

## How much recording is enough?

The answer depends on the signal, the search range and the test. These are retests on separate research datasets. Each fraction includes the cases where Chronos withheld a time. [Explore the field tests online](https://toolbloxindex.github.io/Chronos-OSINT/) or read the [evaluation notes](EVALUATION.md) and [raw counts](web/benchmarks.csv).

### Audio length

The same 88 microphone recordings were searched across 28 days. Each contained electrical hum. A match had to land within five seconds of the measured reference.

| Audio used | Within 5 seconds |
| --- | ---: |
| 60 seconds | 31 / 88 |
| 90 seconds | 63 / 88 |
| 120 seconds | 73 / 88 |
| 180 seconds | 75 / 88 |

### Short video

On four stationary study phones, Auto recovered **12 of 32** fifteen-second excerpts and **8 of 16** thirty-second excerpts within five seconds. At two minutes, all four matched. These windows reuse the same four videos and a small five-day reference archive.

### Crowd noise

With two minutes of audio, **55 of 88** searches landed within five seconds when an unrelated crowd recording was mixed in at equal power. Raising the crowd by 6 dB reduced that to **35 of 88**. Phone noise suppression and the strength of the original hum both matter.

![The 120-second crowd experiment showing 73 original matches, 69 with a quieter crowd, 55 at equal levels and 35 with a louder crowd](docs/crowd.png)

### Everyday media

These retests searched four European grids together. Agreement here means the **grid and calendar month** matched the label. Some recordings informed development, and several groups reuse one phone or photographer. The zeroes in the disagreement column do not rule out false dates. [Other controls exposed errors](EVALUATION.md#what-went-wrong).

| Recordings | Agreed | Disagreed | Withheld |
| --- | ---: | ---: | ---: |
| Fixed research cameras | 7 | 0 | 0 |
| Stationary indoor phones | 3 | 0 | 11 |
| Moving iPhone, light only | 3 | 0 | 20 |
| Phone soundscapes | 3 | 0 | 21 |
| Public iPhone videos, two groups | 0 | 0 | 33 |

Ordinary phone footage is still the hardest case. Chronos withheld a timestamp for all 33 public iPhone videos in these two groups.
## Related projects, Citation & License

- **Companion geolocation tool:** [RouteKey](https://github.com/Toolbloxindex/ROUTEKEY) ([project page](https://www.tomdco.com/projects/routekey)) recovers **where** a GPS-free driving video was filmed purely from OpenStreetMap road geometry (Chronos recovers **when**; RouteKey recovers **where**).
- **Author:** Tomás Correia ([GitHub](https://github.com/Toolbloxindex) · [X](https://x.com/tomdcore) · [tomdco.com](https://www.tomdco.com/projects/chronos)).
- **Citation & License:** Please cite [`CITATION.cff`](CITATION.cff) or link to `https://github.com/Toolbloxindex/Chronos-OSINT`. Original code released under the [MIT License](LICENSE); reference datasets retain their source terms in [`SOURCES.md`](SOURCES.md).
