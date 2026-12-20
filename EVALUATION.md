# Reading the Chronos results

The most useful question is how often a recording yields a defensible estimate. The denominator includes every attempt, including silence, missing channels and weak signals. A high correlation by itself rarely answers that question. In a long archive, similar curves occur at unrelated times.

[Open the interactive field tests](http://127.0.0.1:8787/benchmarks) while Chronos runs, or read the [aggregate CSV](web/benchmarks.csv). [The JSON](web/benchmarks.json) also records fingerprints for the full archive, the matching and test code, and the inputs used for aggregation. See [sources and processing](SOURCES.md) for individual credits.

## How close is close enough?

| Comparison | Target | What it can establish |
| --- | --- | --- |
| Public European recordings | Correct electrical region and UTC month | Agreement with a contributor or device label. Exact seconds are usually unknown. |
| ENF-WHU microphones | Correct day file and start within 5 seconds | Offset from an independent measurement of the voltage. A second column allows 10 seconds. No calendar date is known. |
| Korean study cameras | Within 5 seconds | Agreement with a study filename. Recording clocks have limited precision. |
| North American examples | Correct UTC day | Agreement with software tests or day labels. Display times are approximate to the minute. |
| Voltage control | Within 2 seconds | Ability to locate a clean electrical signal without the acoustic and optical measurement problem. |

The primary European search uses Auto across all four grids with no date restriction. At most the first 180 seconds are used, or 120 for the Spanish cameras. The timestamp is for the beginning of the supplied file. An edited file, a soundtrack added later or a clock that drifts can change what it represents.

### Field evidence

The final comparison below excludes the two demonstration recordings. All four grids were searched together without a supplied date. The 16 Auto readings agreed with the grid, month and published day. No Auto reading survived removal of the labeled month. Both counts are retests on a mixture of study, development and publicly contributed media. Individual clips from the same sources are related.

| Group | Attempts | Matching grid and month | Withheld |
| --- | ---: | ---: | ---: |
| Public iPhone videos from two groups | 33 | 0 | 33 |
| Phone soundscapes | 24 | 3 | 21 |
| Walking iPhone, light only | 23 | 3 | 20 |
| Stationary indoor research phones | 14 | 3 | 11 |
| Fixed cameras | 7 | 7 | 0 |

- The first blind search withheld all nine earlier Wikimedia iPhone clips, all eight indoor VISION clips and all 18 ADVIO walks in that test. Later development used these outcomes. Four of the nine Wikimedia clips cover the same event. Two of the nine have no usable audio.
- A later frozen version, `7c6502f`, tested a separate group of 24 Wikimedia videos from one photographer, 24 phone soundscapes by 16 contributors and seven Spanish fixed-camera clips. The respective month matches were **0/24**, **2/24** and **7/7**. None returned a date when the labeled month was removed. The seven camera estimates were 3 to 15 seconds later than the civil times in the filenames, assuming Spanish summer time.
- The second Wikimedia group deliberately mixed 12 settings with possible electrical sources and 12 comparison scenes. The public uploads are not a random sample of original camera files. Re-encoding, muted audio, outdoor lighting and phone processing all limit interpretation.
- Three additional indoor VISION recordings from previously unused devices were evaluated with the same frozen files, policy and volume as `7c6502f`. Both versions withheld all three. Each had about 71–74 seconds of audio and video and all 86,400 reference seconds on its labeled UTC date. The last build found competing times for one clip and inconsistent matches across time scales for the other two.
- The final retest of the phone soundscapes agreed with three contributor dates out of 24. Both groups of public iPhone videos still yielded no readings. In the two groups of 24 alone, the least complete reference day still had more than 85,000 measured seconds.
- The walking tests use the iPhone video stream without microphone observations. The development and retest sets together include 23 walks. The three recovered walks, A07, A17 and A18, were on **one device on one date**. Their estimates differed from the movie creation tags by 1, 2 and 0 seconds respectively. The tags have no independent clock calibration.
- Indoor VISION creation times can have an unknown time zone and can refer to saving a file. For example, two estimates were 71 seconds earlier and 172 seconds later than the nominal tags. They agree on the date. Their second-level accuracy remains unknown.
- The library and Spanish demonstration recordings are development checks. Neither goes into the main field comparison. A second comparison supplies the known region. It is never substituted for the primary answer.

In the separate North American test, Chronos matched three of six labeled UTC days and withheld the other three. Five recordings supplied 180 seconds. The sixth ended at 121 seconds and was withheld. The primary row includes all six and the exact 180-second row has five. The examples were selected by their original author and lack independently verified clock times.

### Microphone evidence

ENF-WHU IDs 001–042 on 19 day files were used during development. IDs 043–130 occupy nine other day files. The test gallery contains all 28 days. Numerical trajectories from microphone signals are ranked before the separate voltage labels are loaded. The first held-out trial found 31/88 at 60 seconds, 63/88 at 90 seconds, and 72/88 at 120 seconds within five seconds. At four minutes one additional estimate was 5.3 seconds from its voltage label. The table keeps that estimate outside the five-second target.

The ten H0 recordings have no target. The `no_hum` rows count all issued readings as disagreements. Tests at different durations and offsets overlap. Even if no false dates are observed, the sample cannot establish a zero error rate.

The final retest kept the 60- and 90-second counts unchanged. At 120 seconds the count rose from 72 to 73 of 88, while at 180 seconds it fell from 76 to 75. In both of those retests all issued estimates met the five-second target. This trade-off is one reason to avoid promising that every longer excerpt will work.

The crowd experiment adds one of three unrelated real phone soundscapes to each ENF-WHU excerpt. One includes around 100 guests in a restaurant, another contains pub conversation and a third was recorded at an outdoor festival bar. Each is mixed to mono and scaled relative to the **whole** microphone recording at −6, 0 and +6 dB. The same background and position are used at every level for a given recording and duration. No speech or hum is removed from either source. The experiment measures sensitivity to interference under controlled addition. It cannot reproduce a phone's automatic gain control, lossy encoding or suppression of electrical tones.

| Excerpt | Original | Crowd −6 dB | Equal level | Crowd +6 dB |
| --- | ---: | ---: | ---: | ---: |
| 60 seconds | 31/88 | 23/88 | 15/88 | 10/88 |
| 90 seconds | 63/88 | 52/88 | 38/88 | 19/88 |
| 120 seconds | 73/88 | 69/88 | 55/88 | 35/88 |

These are matches within five seconds. There were no incorrect issued times or issued times after removal of the correct day in these 12 conditions. Repeated mixtures of one background are related. In particular, different durations use different portions of that background. None of these numbers estimate the fraction of unselected videos that contain hum.

In development, an alternative way of downweighting moments with loud nearby frequencies recovered two extra dates in 420 mixed excerpts but lost four in 252 unmixed microphone excerpts. It was left out of the release. All four deployed neural networks were trained on simulated inputs. No user recordings were used to fit them.

### Checking a noisy example in two pieces

We selected [Toby Cottrell's recording of the Mole Trap public house](https://archive.org/details/aporee_39464_45112) after observing a match. The contributor used a Samsung S6 Edge. To test consistency, we wrote consecutive sections of the original PCM audio into separate WAV files with fresh headers. Each search used all four European grids without a date range, previous estimate or offset.

The first 180 seconds yielded 12 March 2018 at 12:48:53 UTC. The next 148 yielded 12:51:53 UTC. The two implied file starts were identical. The entry lists 12:55. Its relationship to the precise start of capture is unknown. The published day agrees, and the two independent excerpts support the relative timing. Neither provides an independently calibrated absolute time.

Two of three consecutive 90-second pieces gave that same implied start. Chronos withheld all five 60-second pieces and all ten 30-second pieces. These are separate cuts within each length and overlap across lengths. To repeat the check on a local copy of the original, run the following after setup with `PYTHONPATH` set to the app directory. The script accepts any local uncompressed PCM WAV.

```sh
python3 experiments/check_parts.py recording.wav --root "$CHRONOS_GRID"
python3 experiments/check_parts.py recording.wav --root "$CHRONOS_GRID" --seconds 90 --whole-only
```

### Short clips and controls

The Korean phone set consists of four original stationary study videos. Within a duration the windows are consecutive and nonoverlapping, beginning two seconds into each video. Across durations they overlap heavily. The small Korean archive covers five days. The six other study cameras are a separate cohort. Neither yields a success rate for casual outdoor videos.

| Study phone excerpt | Audio | Light | Auto |
| --- | ---: | ---: | ---: |
| 10 seconds | 0/48 | 5/48 | 8/48 |
| 15 seconds | 0/32 | 12/32 | 12/32 |
| 30 seconds | 0/16 | 8/16 | 8/16 |
| 60 seconds | 2/8 | 5/8 | 5/8 |
| 120 seconds | 3/4 | 3/4 | 4/4 |

These are final retests within five seconds of the study labels. Auto may accept a time when the two channels agree even if neither carries enough evidence alone. Across all nine lengths for the four phones and six other cameras, the final test issued no readings after exclusion of the correct day.

A different control uses Danish voltage measurements to synthesize sound and brightness, then searches the European archive using Finnish grid observations for the Nordic region. On 60 cases at each duration in the second half of 2019, the first test recovered 3 at 24 seconds, 24 at 30 seconds, 57 at 45 seconds and 59 at a minute. These are simulated sensor measurements. The test checks differences between stations.

On direct-voltage controls, the half-second check located 620/704 excerpts at 15 seconds within two seconds of the reference in a later retest. Direct measurements are much cleaner than room sound. The app uses measured half-seconds only where present. It never creates missing measurements to fill a gap.

The CSV also includes two sets of generated controls. Both use a five-second tolerance. These checks isolate the search and extraction algorithms. They cannot establish accuracy on real phone recordings.

- `synthetic_tone` uses 200 generated signals per duration across four European grids. Electrical order, noise, amplitude, local disturbance and timing vary. A second search condition supplies the correct region, then excludes retained candidates within 24 hours of the target. Each recording also has three separate tests with a wrong region selected. Across all four grids, 41/200 passed at 15 seconds, 128/200 at 30 seconds and 159/200 at 45 seconds. There were no false readings in the 1,800 main tests, 1,800 exclusion tests or 5,400 wrong-grid tests.
- `synthetic_motion` compares the British and Nordic grids. The validation series has 22 scenes per profile per duration. Five profiles use grid-driven light mixed with simulated camera movement and three use a screen, unrelated lighting or darkness. The exclusion test removes the whole source region. The same source patterns are shared across profiles.
- After tightening the long-walk check, a new simulation used 16 scenes in each of two profiles at 150 and 180 seconds. The system recovered 29 of 32 ordinary simulated walks and one of 32 walks under mixed lighting. No time fell outside the five-second target and no time was issued with the source grid removed. The difference between these two profiles shows how strongly simulated success depends on the lighting assumptions.

### What went wrong

1. On the first test of the six other Korean cameras, removing the correct day caused two false Auto readings in 360 windows. On the 24-second direct-voltage test, one of 350 eligible windows returned a date after omission, among 352 attempted windows. Both the whole-second and half-second checks chose that same false time.
2. Further development found a misleading short camera fit and a 60-second microphone excerpt that passed at the wrong time after the correct day was removed. Tighter residual checks now limit the amount of phase error that a large score gap can excuse.
3. An experimental moving-camera search found two false times even with the true record available, plus one with the wrong region forced. The revised check requires support from local phase changes or a close agreement with the original level search. The three failures were replayed and withheld.
4. A separate validation series exposed a false date on a simulated 150-second British walk under mixed light when forced to search the Nordic grid. The two-grid search withheld the time. Requiring the same minimum phase-change correlation on long walks as on short ones withheld the false date on replay. The CSV keeps the original validation count. Only the later motion rows marked `current` use the revised check.
5. Repeating an experiment after a correction is a regression test. The first measurements remain visible in the CSV. None of the later comparisons should be described as a fresh blind evaluation of the same files.

## Interpreting the CSV

In each row, `agree + disagree + withheld = total`. Only issued results can agree or disagree. The column `after_exclusion` counts estimates that survived a negative control, out of `exclusion_trials`. Older voltage extracts occasionally lacked a continuous signal and could not enter that control. Each such attempt remains in the main denominator. Rows may share a recording or be different views of one comparison. Do not sum durations, channels or repetitions as if they were independent.

For European field trials the scorer removes the full labeled UTC month before a second search. For ENF-WHU and the Korean study it omits the day from the separate day-level candidate lists. Some synthetic and North American comparisons filter already retained candidates. Those controls have fewer possible rivals than a complete second search.

## Speed and implementation checks

On the development Mac with an Apple M4, each file below was analyzed three times in a fresh CLI process using the full local volume, Auto and all European grids. These are medians. Processing includes decoding, extraction and matching. End to end also includes Python startup and writing JSON. The OS may have cached the archive. Other benchmark jobs were running. These figures do not include transferring a file through a browser.

| Input | Excerpt | Processing | End to end |
| --- | ---: | ---: | ---: |
| Real pub recording | 180 s | 2.08 s | 2.86 s |
| Generated calibration film | 24 s | 1.71 s | 2.44 s |
| Generated calibration tone | 24 s | 0.90 s | 1.61 s |

The Python process orchestrates decoding, signal processing and decisions. NumPy and SciPy perform numerical operations in compiled code. The rolling archive search runs in C++ or on the Apple GPU using Metal. Rewriting the orchestration in another language would leave most of this work unchanged.

An Apple M4 development comparison checked 8,098,724,352 eligible starts across six European queries. The native CPU and Metal paths retained the same 89,544 candidates. Two monthly first positions changed on exactly tied scores. The final decisions agreed. Across these cases, median search-only times from three runs ranged from 0.64 to 1.09 seconds on Metal and 1.91 to 2.54 seconds on the CPU. Input transfer, decoding and signal estimation are additional. Later releases include extra phase checks.

In a separate 18-case decoder comparison, 26,043 frames had identical brightness tiles and presentation times through AVFoundation and FFmpeg. Total video decoding time on that machine was 11.49 seconds versus 31.63 seconds. These timings depend on hardware, file type and load.

## Repeating measurements

Work from the repository root after setup. These optional research steps use large downloads. The normal website performs no research downloads. Historical inputs require the corresponding archive and the original source versions. A new measurement cannot reconstruct the predictions of an older engine.

```sh
export PYTHONPATH="$PWD/app"
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p research/validation
python3 tests/fetch_whu.py research/whu --voltage-only
python3 tests/whu_wide.py all
python3 tests/whu_truth.py
python3 tests/microphones.py research/validation/microphones-test.json --cohort test
python3 tests/microphones.py research/validation/microphones-later.json --cohort test --offset 55 --lengths 30 45 60 90 120 150 180
python3 tests/fetch_aporee.py aporee_28788_33161 aporee_39464_45112 aporee_55531_63474
python3 tests/crowd.py research/validation/crowd-test.json --cohort test
```

For European trials, point `CHRONOS_GRID` at a full volume. The small practice archive cannot evaluate the field cohorts. The following example repeats the 24-phone video comparison. Keep prediction and scoring separate.

```sh
python3 tests/fetch_commons.py --everyday
python3 tests/field_primary.py research/validation --root "$CHRONOS_GRID" --groups everyday
python3 tests/score_natural.py research/validation/everyday.json research/validation/everyday-audit.json --root "$CHRONOS_GRID" --controls
```

To repeat the two simulated controls, use the same seeds and the full volume. The moving-camera generator also reads the original unpacked British and Nordic measurements for its simulated scenes.

```sh
python3 tests/short_recordings.py research/sharp-release.json --root "$CHRONOS_GRID" --count 200 --seed 9875127 --lengths 10 12 15 18 20 24 30 40 45
python3 tests/walking_search.py research/rotation-gates.json --root "$CHRONOS_GRID" --seed 2529123 --count 22 --lengths 90 120 150 180 --profiles walk mixed offices hall lift screen pwm dark
python3 tests/walking_search.py research/rotation-confirm.json --root "$CHRONOS_GRID" --seed 81903011 --count 16 --lengths 150 180 --profiles walk mixed
```

The other cohort preparation scripts are `fetch_aporee.py`, `fetch_advio.py`, `fetch_vision.py`, `fetch_commons.py` and `fetch_mov.py` under `tests/`. Their arguments select additional groups. `collect.py kr` and `app/bank.py --kr` require the study's original media and logger files. `tests/phones.py` compares the microphone, light and Auto results. The `experiments/scorecard.py` script expects the complete local history of evaluation logs, including earlier builds. The included CSV and JSON are already aggregated. To produce a self-contained offline copy from those counts, use the following command.

```sh
python3 experiments/standalone_report.py "Chronos field tests.html"
```
