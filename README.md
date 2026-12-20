# Chronos

Estimate when an audio or video file started by matching electrical hum and light flicker to historical power grid measurements. Chronos runs locally and can withhold a time when the evidence is weak.

![Chronos on the practice archive, with the measured spectrum of a calibration tone and controls for grid, signal, excerpt and date](docs/analyzer.png)

## Run the two examples

Start on macOS with Python 3.11 or newer, FFmpeg and ffprobe on your path. With Homebrew, `brew install python ffmpeg pkg-config` provides the main tools. Setup downloads Python dependencies into `.venv` and tries to build the optional native helpers. The examples work offline after setup.

```sh
git clone https://github.com/Toolbloxindex/Chronos-OSINT.git
cd Chronos-OSINT
./setup.sh
./chronos start
```

Open [Chronos on this computer](http://127.0.0.1:8787/) and select **Try an example**. Both examples run the matcher. To stop the service, run `./chronos stop`.

| Example | Input | Expected start in UTC |
| --- | --- | --- |
| Room lighting | Two minutes of measured brightness from a research camera in Spain | 8 May 2019, around 18:05:05 |
| Calibration tone | 24 seconds of synthesized hum following a British grid measurement | 8 March 2025, 13:15:12 |

**The included archive covers three months.** It contains continental Europe in May 2019, Great Britain in March 2025 and Ireland in July 2015. The research archive used for the field tests is separate. [Build a larger archive from public measurements](docs/reference.md) or point Chronos at an existing `.grid` file.

## Analyze a recording

1. Open **Coverage**. Check the grid and month where the recording was made. An uncovered date can lead to a convincing false match.
2. Drop the original file into Chronos. Try **Auto** and two or three uninterrupted minutes with the original sound and steady electric light. For longer recordings, use **Custom excerpt** to avoid cuts.
3. Choose **Analyze recording**. Inspect the traces and any competing matches. **Save report** exports a printable page, a CSV comparison or diagnostic JSON.

![A real lookup of the room lighting example, showing the UTC estimate and the measured and reference frequency traces](docs/reading.png)

The estimate refers to the start of the supplied file. Recorder drift, local grid variation, trimming or replaced audio can shift the result by seconds or more. A match cannot establish authenticity.

## How often does it work?

These are retests on the larger archive, searching four European grids together. Agreement means the **grid and calendar month** matched the label. The denominator includes withheld results. Some recordings informed development, and several groups reuse one phone or photographer.

| Recordings | Agreed | Disagreed | Withheld |
| --- | ---: | ---: | ---: |
| Public iPhone videos, two groups | 0 | 0 | 33 |
| Phone soundscapes | 3 | 0 | 21 |
| Moving iPhone, light only | 3 | 0 | 20 |
| Stationary indoor phones | 3 | 0 | 11 |
| Fixed research cameras | 7 | 0 | 0 |

Short, edited or outdoor phone clips often lack the signal. Controlled tests have also produced incorrect dates. [Read the evaluation](EVALUATION.md) for the first attempts, time errors and negative controls. The [interactive field tests](http://127.0.0.1:8787/benchmarks) run with the app. The [counts](web/benchmarks.csv) are available directly.

## Privacy and implementation

The browser sends recordings to a service bound to this computer. The matcher uses signal traces and elapsed media time. It receives no file path, creation date or location tags. Decoding and matching need no remote API. Review diagnostic exports before sharing them, especially rejected search candidates.

Python coordinates the pipeline. C++ and optional Apple Metal accelerate the search. NumPy provides a fallback. Model weights and fonts ship with the project.

[Use the interface and CLI](docs/guide.md) · [Install reference data](docs/reference.md) · [Run the checks](docs/development.md) · [Sources and terms](SOURCES.md)

Supported by National Energy SO Open Data.
