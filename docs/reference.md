# Reference data

Chronos needs measurements from the electrical grid that powered the scene at the time of recording. **Coverage** shows what this installation can actually search. Select a grid and a month to inspect gaps. Choose **Search month** to use that month as a UTC date filter.

## Start with the starter archive

`examples/mini.grid` covers four months. The pendulum film uses Ireland in July 2015. The pub recording uses Great Britain in March 2018. Continental Europe in May 2019 and Great Britain in March 2025 support the two additional calibration inputs. It cannot date a recent recording outside those months.

## Build from public Open-ENF releases

After [setup](../README.md#run-it-locally), download either or both of Chris Hodges’s data files. Select the uncompressed `.freqdb` on each record. Keep the files outside the repository.

| Published data | Input filename | Range used by Chronos |
| --- | --- | --- |
| [Great Britain](https://doi.org/10.5281/zenodo.7741427) | `GB_50_2014-2021.freqdb` | January 2014 through December 2021 |
| [Continental Europe](https://doi.org/10.5281/zenodo.7809233) | `DE_50_2010-2021.freq.freqdb` | January 2010 to 31 December 2020, 23:00 UTC exclusive |

The builder checks the input files against the hashes of the two releases used here. Both files together take about 1.3 GB. Leave at least 3 GB free after downloading them. On macOS, run this from the repository root. Omit the line for any region you did not download.

```sh
.venv/bin/python scripts/build_grid.py \
  --gb "$HOME/Downloads/GB_50_2014-2021.freqdb" \
  --de "$HOME/Downloads/DE_50_2010-2021.freq.freqdb"
```

The builder reads local files, retains coverage for the examples and verifies the packed samples before creating `data/Chronos.grid`. It refuses to overwrite an existing file. Pass `--output data/other.grid` to choose another destination. The source and destination need a filesystem that supports links. No recording or reference data is uploaded.

Stop the running instance before changing archives. Then run the following commands.

```sh
./chronos verify data/Chronos.grid
./chronos start --data data/Chronos.grid
```

Check the first and last months in **Coverage**. Gaps are normal. Some continental measurements are four seconds apart. Those intervals require at least two minutes of recording. Building both releases retains one British practice month in 2025 and one Irish month in 2015. It does not provide continuous coverage to 2025.

## Use an existing volume

```sh
./chronos stop
./chronos start --data "/path/to/Chronos.grid"
```

For a single command-line search, pass the same `--data` option to `./chronos recording.mov`. To switch back to the examples, stop the service and run `./chronos start --data examples/mini.grid`.

Without an explicit path, the launcher checks `CHRONOS_GRID`, then looks for `Chronos.grid` in `data/`, the project root and its parent. If none exists, local unpacked references can take precedence over the starter archive. Explicit paths make comparisons repeatable.

The larger research volume combines several sources, clock adjustments and grids. The two public downloads reproduce only a subset. See [source credits and processing notes](../SOURCES.md) for the data terms, corrections, gaps and North American and Korean study samples.
