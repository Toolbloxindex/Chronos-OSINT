# Chronos

Chronos estimates when a recording started by matching tiny changes in the frequency of the electrical grid. A microphone may pick them up in the hum of a motor or transformer. A camera may capture them in the flicker of mains-powered lights. The website runs on the same computer as the decoder, search engine and reference archive.

**An experimental signal detector for research.** Many ordinary phone clips contain too little stable hum or flicker to date. A result is a candidate with diagnostics. It cannot authenticate media. An “insufficient evidence” decision is a normal outcome.

## Try it locally

The easiest path is macOS with Python 3.11 or newer, a recent FFmpeg and ffprobe on PATH, and a C++17 compiler. With Homebrew, `brew install python ffmpeg pkg-config` provides the main tools. The software decoder and numerical fallback also work without Apple hardware. Use a current FFmpeg with the `fd` protocol for anonymous uploads.

```sh
./setup.sh
./chronos start
```

Open [the local website](http://127.0.0.1:8787/) and choose **Try an example**. On a clean checkout the starter archive covers three calendar months only. Both examples run the real lookup on local data.

On macOS, after setup, double-click **Open Chronos.command** to reopen the website and **Stop Chronos.command** to close the local service. Closing the browser alone leaves the service available. Running `./chronos start` again reuses this installation's active instance.

| Example | Input | Expected result in UTC |
| --- | --- | --- |
| Calibration tone | 24 s of generated hum | 8 March 2025, 13:15:12 · Great Britain |
| Room lighting | Two minutes of measured brightness from a research camera | About 8 May 2019, 18:05:05 · Continental Europe |

The third month, July 2015 on the Irish grid, supports the separate generated calibration film. The small archive is built from licensed monthly data. Its limited search is easier than a multi-year search. Credit and processing details are in [SOURCES.md](SOURCES.md).

## Use your own recording

1. Install a full `Chronos.grid` in the project root or its `data/` folder. Alternatively pass `--data /path/to/Chronos.grid` to a new instance. Stop the previous instance before switching volumes.
2. Check **Coverage**. Choose the grid where the recording was made if known. Calendar limits refer to UTC. Gaps exist within and between months.
3. Drop a local recording on the page. Auto checks both streams. A separate audio companion should start at exactly the same instant as the movie.
4. Start with two uninterrupted minutes. Shorter excerpts can work when there is a clear tone or steady lighting. Use the silent preview and the excerpt slider to choose a steady scene. Cuts, dubbing, frame-rate changes, daylight, moving subjects and lamps with regulated drivers can defeat the measurement.
5. Review the evidence. Save an offline HTML report, CSV comparison or diagnostic JSON. Rejected leading times in the diagnostic data are for research only.

The full personal volume is managed separately because the underlying data have different terms. Its European regions are continental Europe, Great Britain, the Nordic grid and the island of Ireland. Four North American grids have limited samples in March–May 2026 with approximate clocks. The Korean set spans five days in September 2021. Dates outside installed coverage cannot be recovered with this method.

### Can it hear hum in a crowd?

Sometimes. Chronos tracks the changing phase of several electrical tones. Speech can cover one tone while another remains audible to the microphone. The phone may also remove the hum before saving the recording. Keep original sound when possible, avoid processed or forwarded copies, and look for a continuous scene near mains-powered equipment.

The app matched the contributor's calendar day for [Toby Cottrell's English pub recording](https://archive.org/details/aporee_39464_45112). Splitting the original into two WAV files gave estimates exactly 180 seconds apart for the first 180 seconds and the next 148. It withheld a date for a [restaurant party with about 100 guests](https://archive.org/details/aporee_28788_33161). Neither case establishes a general success rate.

See [the crowd experiment](http://127.0.0.1:8787/benchmarks#crowd) to compare 60, 90 and 120 seconds of audio at several noise levels.

### What to expect

The first tests withheld all nine public iPhone videos in one group and all 24 in another. Seven clips from fixed cameras all produced dates agreeing with their published labels. The difference matters when interpreting short laboratory clips.

Open [Accuracy & field tests](http://127.0.0.1:8787/benchmarks) while the service is running to compare track, duration and noise level. See the [evaluation notes](EVALUATION.md) and [aggregate results](web/benchmarks.csv) for the controls, retests and known errors.

### Command line

```sh
./chronos check
./chronos --example tone
./chronos --example room
./chronos recording.mov --grid eu --mode auto --seconds 120 --json
./chronos recording.wav --grid gb --offset 10 --seconds 45
./chronos verify examples/mini.grid
./chronos status
./chronos stop
```

The launcher also recognizes `CHRONOS_GRID`. To select the practice archive explicitly, run `./chronos start --data examples/mini.grid`. Use `--help` for the grid codes, paired media, date bounds and additional options. Offsets refer to elapsed media time. The estimated file start subtracts the chosen offset.

## How it works

- FFmpeg reads sound and presentation timing. A local macOS helper can accelerate compatible H.264 and HEVC movies. Only small luminance tiles, 8 kHz audio samples and relative media timing reach the signal estimators. The matcher receives numeric traces without the file path, creation tags, recording date or device label.
- The audio path tracks harmonic phase and checks multiple carriers. The optical path combines frame timing, rolling-shutter structure and motion correction. Small local neural networks assist selected low-signal cases.
- Python coordinates the stages. Native C++ and optional Apple Metal scan the reference data. The search ranks eligible starts and checks the leading intervals at multiple time scales. It tests opposing timing hypotheses and can decline a high-correlation match if alternatives are too close.
- A moving-camera check compares local light phase differences and changes in the estimated frequency. It can revisit a weak first match. Both measurements use the same pixels. The sound and light checks are kept separate.
- The server binds to loopback. A local file is read through the browser and the local service. Temporary input is released after decoding. The app does not stream to speakers, upload to a cloud model or fetch data during analysis. Separate reference and research import scripts use the network.

## Verification

```sh
export PYTHONPATH="$PWD/app"
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s app
CHRONOS_CPU=1 .venv/bin/python -m unittest discover -s tests
```

Tests in `tests/test_*.py` cover numerical agreement, clock boundaries, invalid samples, web handling and cancellation. The other scripts in `tests/` are separate evaluation tools, some of which require large source datasets. `tests/field_primary.py` records matcher and archive fingerprints before a field trial. `tests/score_natural.py` scores the saved predictions afterward. Preserve abstentions in the denominator and keep controlled simulations, real recordings, and repeated excerpts separate.

The first blind trial on nine casual public phone videos produced no reportable dates. Four videos came from one event. The system also declined eight indoor research phone recordings and eighteen handheld or outdoor clips in that trial. This limits the conclusions that can be drawn from much stronger controlled examples.

### Layout

| Directory | Contents |
| --- | --- |
| `app/` | Launchers, server, signal extraction, matching and decision rules |
| `native/` | C++, Metal and macOS movie decoding helpers |
| `web/` | Local interface, original visualizations, report writer and fonts |
| `examples/` | Two test inputs and a small practice archive |
| `models/` | Numeric weights and covariance profiles |
| `experiments/` | Reference preparation, simulation and training scripts |
| `tests/` | Unit tests, controls and reproducible evaluation scripts |

See [source credits and restrictions](SOURCES.md) before sharing any data or derivative work.
