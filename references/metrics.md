# Metrics

Definitions used by `scripts/report.py`. All errors are computed on the
**original** scale of the target (inverse-transformed), not on normalised values.

## Point metrics

For a horizon of `H` steps and `F` features:

| Metric | Formula | Notes |
|---|---|---|
| MAE | `mean(|y - ŷ|)` | robust, same unit as the target |
| MSE | `mean((y - ŷ)²)` | penalises large errors |
| RMSE | `sqrt(MSE)` | same unit as the target |
| MAPE | `mean(|y - ŷ| / max(|y|, ε))` | unstable when the target crosses zero |

`report.py` also recognises `ADE` and `FDE` for trajectory work:

- **ADE** — mean Euclidean distance over all predicted steps of a window.
- **FDE** — Euclidean distance at the final predicted step only.

## Protocol choices that change the numbers

Report the protocol next to the table, because these choices move MAE by tens of
percent:

1. **Window-level vs stitched.** Window-level averages errors over independent
   `(seq_len → pred_len)` windows. Stitched evaluation concatenates consecutive
   windows and averages overlapping predictions; it systematically lowers the
   error and is not comparable across papers. Pick one and say which.
2. **Normalised vs original scale.** Metrics computed on normalised tensors are
   not interpretable physically. Always invert the transform first.
3. **Per-horizon reporting.** A single number hides the short-horizon behaviour.
   Report at least `{1 step, middle step, last step}`.

## Is a difference real?

A lower mean is not evidence of improvement on its own. Recommended check:

- **Paired bootstrap** over windows: resample window *indices* with replacement
  `B = 1000` times, recompute the metric difference for each resample, and report
  the 95 % percentile interval. If the interval excludes 0, the gap is credible.
- Paired resampling is required — resampling the two models independently
  destroys the correlation between them and inflates the interval.

Report as: `ΔMAE = 12.3 m [95 % CI 4.1, 21.0]`, not `p < 0.05` alone.
