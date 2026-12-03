# Troubleshooting

## `project directory not found` / `run.py not found`

The scripts require the directory that **directly contains** `run.py`. Passing a
repository root that only contains `src/` or a nested project folder fails fast by
design. Check with:

```bash
ls <project_dir>/run.py
```

## Every model reports identical metrics

Almost always a results-path collision: all runs wrote to the same
`results/<setting>/` directory. Give each run a distinct setting name, then check
that `report.py` finds one directory per model:

```bash
python -c "from pathlib import Path; print([p.name for p in Path('results').iterdir()][:10])"
```

`report.py` lists unmatched models under **Missing runs** rather than silently
reusing another model's numbers.

## `preprocess.py` produced 0 windows

Work through these in order:

1. `--feature_cols` names do not match the CSV header (units or casing differ).
2. The `track_id` column parsed as float because of missing values; cast it to a
   stable identifier before grouping.
3. Tracks are shorter than `seq_len + pred_len`. Lower the lengths, or pass
   `--min_track_len` explicitly.

The JSON report distinguishes the causes: `dropped_nonfinite_rows` means bad
values, `dropped_short_tracks` means insufficient length.

## CUDA out of memory mid-sweep

`compare.sh` runs models sequentially, so OOM usually means the largest model
alone exceeds the device. Lower `--batch_size`, or split the model list across
GPUs manually.

## Loss becomes `nan`

Check in this order: (1) NaN/inf rows survived preprocessing — `preprocess.py`
drops non-finite rows and reports the count; (2) learning rate too high for the
batch size; (3) a division by a near-zero target variance in a normalisation
layer.

## Results not reproducible

Seed, dropout, window sampling and the normalisation split must all be pinned.
If a run is reproducible only after fixing one of these per model, the comparison
is invalid — record it as a separate setting instead.
