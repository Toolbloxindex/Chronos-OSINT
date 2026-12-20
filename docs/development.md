# Development and verification

Run the following from the repository root after [setup](../README.md#run-it-locally).

```sh
./scripts/check.sh
CHRONOS_CPU=1 ./scripts/check.sh
CHRONOS_NUMPY=1 ./scripts/check.sh
```

Each run verifies the starter volume, checks that both examples and the two calibration inputs reproduce their expected estimates, runs the test suites in `tests/` and `app/`, and checks JavaScript syntax when Node.js is available. The first run uses available accelerators. The others exercise the CPU and NumPy paths. Hardware-specific tests may be skipped. Use a recent FFmpeg and ffprobe. A C++17 compiler enables native CPU search. Metal and accelerated movie decoding are optional macOS features.

## Browser checks

The analyzer itself has no JavaScript build step. Optional interface tests use Node.js and installed Google Chrome. Install the two test dependencies into the ignored `.run` folder, then run a separate instance with the starter archive on an unused port.

```sh
npm install --prefix .run/web-tests --no-save playwright-core@1.66.1 @axe-core/playwright@4.14.1
./chronos start --no-open --port 8895 --data examples/mini.grid
NODE_PATH="$PWD/.run/web-tests/node_modules" node scripts/check_web.cjs 8895
./chronos stop --port 8895
```

This checks layout at multiple widths, accessibility rules, keyboard navigation in the calendar and chart, an actual lookup, and the number of plotted cases on each field-test panel. The browser check blocks requests outside the local instance.

The two original calibration inputs are still available via `./chronos --example tone` and `./chronos --example room`. The latter contains numerical brightness measurements.

## Publishing the field tests

Run `python3 experiments/standalone_report.py --public index.html` to build the [public explorer](https://toolbloxindex.github.io/Chronos-OSINT/). The `gh-pages` branch contains only that file and `.nojekyll`. The page embeds the same data and fonts as the offline report and links to the published release. Omit `--public` to build an offline copy that links back to a running local analyzer.

## Code map

| Location | Role |
| --- | --- |
| `app/` | Python orchestration, signal extraction, matching, decision rules and local service |
| `native/` | C++ search, Metal kernels and macOS movie decoding helpers |
| `web/` | Interface, plots, exports, field-test explorer and local fonts |
| `examples/` | Vigo camera footage, pub audio, calibration inputs and four example months |
| `models/` | Numeric weights and covariance profiles |
| `scripts/` | Local archive builder and release checks |
| `experiments/` | Reference preparation, simulation, model training and analysis |
| `tests/` | Unit tests, controls and field trials |

FFmpeg reads sound and presentation timing. An optional macOS helper handles compatible H.264 and HEVC movies. The estimators use small luminance tiles, 8 kHz audio samples and relative media timing. The audio path tracks harmonic phase and checks multiple carriers. The optical path combines frame timing, rolling-shutter structure and motion correction. Small local neural networks assist selected low-signal cases.

The search tests the leading intervals at multiple time scales. A moving-camera check compares local light phase differences and changes in estimated frequency. Both measurements use the same pixels. Sound and light are evaluated separately.

## Reproducing the evaluation

The public test counts represent the evaluated matcher and a separate reference volume. The fingerprint in the field-test data describes the [evaluated code](https://github.com/Toolbloxindex/Chronos-OSINT/tree/3f8a86f55087cf523eb1e8f9ec8bd85d1f0d0a14). The public interface subsequently gained two media examples. Their selection and delivery changed the source fingerprint without changing the scoring rules. The compact example archive is suitable for the smoke tests only. `tests/field_primary.py` records matcher and archive fingerprints before a field trial. `tests/score_natural.py` scores the saved predictions afterward. Preserve withheld results in the denominator. Keep controlled mixtures, original recordings and repeated excerpts separate.

See [evaluation notes](../EVALUATION.md) for protocols and [sources](../SOURCES.md) for data terms. Some experiment scripts download additional data. Keep recordings, test predictions, local paths and large archives out of commits.

To package the existing field-test explorer as a standalone offline page, run the following command.

```sh
.venv/bin/python experiments/standalone_report.py .run/field-tests.html
```
