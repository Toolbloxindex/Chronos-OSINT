# Using Chronos

After [setup](../README.md#run-the-two-examples), use `./chronos start` or double-click **Open Chronos.command** on macOS. The local service stays available after the browser tab closes. Use `./chronos status` to check it, then `./chronos stop` or **Stop Chronos.command** when finished.

## Choose a recording

- Prefer an original recording with two or three uninterrupted minutes. A phone may suppress hum, and a forwarded video can lose the lighting pattern during compression.
- **Auto** checks sound and picture when available. Choose **Audio** for the microphone alone or **Video** to inspect only the image. A silent preview does not indicate whether the file has audio.
- A separate audio companion must begin at the same instant as the video. Replaced sound, dubbing and cuts can date a different event.
- In **Coverage**, select a month to inspect how much was measured. The arrow keys move one month horizontally and one year vertically. **Search month** applies that grid and date range. **Reset** clears the filters.
- On a longer movie, select **Custom excerpt** and use the preview to avoid cuts, fast camera movement and transitions. The file start is inferred by subtracting the excerpt offset from the matching time.

## Interpret the result

**Estimated file start** means a candidate passed the signal, fit and separation checks. The time is in UTC. Switching to local time uses the browser’s time zone. Clock drift and variation across the grid can shift the estimate.

**Insufficient evidence** means no time passed. An absent reference, competing matches or a weak recording can all lead here. Try a longer continuous scene. Only narrow the grid or date if you have independent evidence for that constraint.

In **Frequency comparison**, switch between **Overlay** and **Difference**. Use the pointer or focus the chart and use the arrow keys to inspect individual samples. Larger correlation measures similarity. It does not give the probability that a date is correct. **Inspect the search** shows how well the leading candidate separates from alternatives.

**Save report** offers printable HTML, diagnostic JSON and, when available, a CSV with the plotted curves. The diagnostic file can include the leading rejected time. Do not treat it as an estimate.

## Can speech cover the hum?

Yes. Speech or music can mask individual tones, and some phones filter them out before writing the file. The matcher can sometimes follow other harmonics. Try the original audio, an interval near mains-powered equipment, or another independent recording from the same scene.

Chronos matched the contributor's calendar day for [Toby Cottrell's English pub recording](https://archive.org/details/aporee_39464_45112). Two non-overlapping pieces implied the same start. It withheld a time for a [restaurant party with about 100 guests](https://archive.org/details/aporee_28788_33161). See [the noise experiment](http://127.0.0.1:8787/benchmarks#crowd) while the service is running, or read the [evaluation](../EVALUATION.md).

## Command line

```sh
./chronos check
./chronos --example tone --data examples/mini.grid
./chronos --example room --data examples/mini.grid
./chronos recording.mov --grid eu --mode auto --seconds 120 --json
./chronos recording.wav --grid gb --offset 10 --seconds 45
./chronos recording.mov --companion recording.wav --grid de --from 2019-05-01 --to 2019-05-31
./chronos --help
```

All date limits are UTC. The CLI accepts offsets in seconds. Use `--data` to select an [installed archive](reference.md) explicitly.
