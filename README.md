# wc-plume-applicator

Applies a gas plume detector to multibeam echosounder water column data. It
reads a folder of ping `.mat` files and a detector made by
[wc-plumestats-detect](https://github.com/RamonKalski/wc-plumestats-detect),
and writes one table that says, for every ping, whether it holds a gas plume.

The detector file is read first to work out what that detector needs: its
height definition, the processing stages and features it uses, and the
measures of its quality control. Only those are computed for the new pings;
everything else is skipped. The decisions are the same as those of the full
pipeline.

## Requirements

- Python 3.10 to 3.13
- The packages in `requirements.txt`:

  ```
  python -m pip install -r requirements.txt
  ```

- Use the same scikit-learn version the detector was made with. A detector
  saved with one version may not open, or may score differently, with another.

## Usage

```
python apply_model.py MODEL.pkl INPUT_FOLDER OUTPUT.csv
```

For example:

```
python apply_model.py final_model.pkl C:\data\new_pings plumes.csv
```

`MODEL.pkl` is the `models/final_model.pkl` file from a wc-plumestats-detect
run. All `.mat` files in the input folder and its subfolders are read. The
work runs in parallel on all processor cores but one; use `--workers 4` to
set the number.

The script prints what the detector needs and what it skips, for example:

```
model: logistic regression, beneath heights, threshold 0.4426
computes: stage 1 (101 of 108 features), stage 2 (104 of 108 features), stage 3 (100 of 108 features)
skips: alongbeam heights
```

### Options

| Option | What it does |
|---|---|
| `--workers 4` | number of parallel workers (default: all processor cores but one) |
| `--ignore depth valid` | skips quality rules, so the detector also judges pings unlike its training data (see Output) |
| `--every 10` | judges every 10th ping of each file, for a faster first look at a large survey |

## Converting Sentry AUV data

`kmwcd2mat.py` turns Kongsberg `.kmwcd` files and a Sentry `nav_injector`
`.csv` file into compact `.mat` files. It is a Python version of
`convert_kmwcd_folder.m` and writes the same files, so `load_wc.m` can open
them too; no MATLAB or Octave is needed.

```
python kmwcd2mat.py RAW_FOLDER NAV.csv OUT_FOLDER
```

Files already in the output folder are skipped, so a stopped run can be
started again. `apply_model.py` reads these compact files directly and
rebuilds each ping the way `load_wc.m` does.

## Input files

Either compact files made by `kmwcd2mat.py`, or files in the `sonar2mat`
layout:

| Variable | Size | Description |
|---|---|---|
| `amplitude` | samples × beams × pings | echo strength |
| `X`, `Y` | samples × beams × pings | across-track and vertical position of each sample (m) |
| `DRy` | pings × beams | vertical position of the seafloor detection (m) |
| `pingNumber` | pings × 1 | sonar ping counter |
| `Lat`, `Lon` | pings × 1 | position (decimal degrees) |

No labels are needed.

## Output

A `.csv` file with one row per judged ping:

| Column | Description |
|---|---|
| `file` | name of the `.mat` file |
| `ping` | sonar ping counter |
| `lat`, `lon` | position (decimal degrees) |
| `plume` | 1 = gas plume, 0 = no gas plume |

Pings that fail the detector's quality control are not judged and are left
out of the table; the number failing each rule is printed. With the detector
of run run_py1 the rules are:

| Rule | Fails when |
|---|---|
| `depth` | seafloor shallower than 130 m |
| `valid` | less than half of the window above the seafloor holds data |
| `bottom` | seafloor detections on fewer than 80% of the beams |
| `floor` | more than half of the window at the lowest recorded value |
| `stage3` | too little spread to remove the background |

Sentry AUV data fails `depth` and `valid` for every ping: the sonar flies
about 25 m above the seafloor, so the "depth" it sees is about 25 m and only
about a sixth of the 100 m window holds data. Use `--ignore depth valid` to
judge those pings anyway. The detector was trained on ship data from a 30 kHz
EM302; AUV data from an EM2040 differs in frequency, range and echo levels,
so this is a test of how the detector does on truly new data.

## Files

| File | Contents |
|---|---|
| `apply_model.py` | reads the detector, works out what it needs, processes the files and writes the table |
| `kmwcd2mat.py` | converts Sentry `.kmwcd` files and nav to compact `.mat` files |
| `pings.py` | reads the `.mat` files; height above the seafloor; background removal |
| `features.py` | the 108 features, or only the ones a detector needs |
| `models.py` | scores pings with the detector |

## Notes

- A ping is flagged when its score reaches the detector's threshold. The
  threshold of run run_py1 flags 20% of non-plume pings in testing, and
  flags 53% of plume pings. The share flagged on a new survey can differ;
  check it on a few labeled files from that survey first.
- If the detector uses neighbor averages (the mean of a feature over nearby
  pings), all pings in the input folder that pass quality control are used
  as neighbors, so run a whole survey area at once.
- Open only detector files you trust: a `.pkl` file can run code when it is
  loaded.
- Speed: with the detector of run run_py1, about 0.6 s per ping of ship
  data and about 5.5 s per ping of Sentry EM2040 data on one processor core,
  most of it for the height remapping. Use `--every` for a first look at a
  large survey.

## License

MIT. See [LICENSE](LICENSE). You are free to use, change and share this code.
