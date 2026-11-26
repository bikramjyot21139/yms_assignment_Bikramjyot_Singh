# NOTES

## Approach in one paragraph

For each (day, stock) I estimate the probability that the stock leaves the ±2% band around the previous close, using only the info files dated on or before that day, and flag it when the probability is above a threshold. The probability is the average of two small linear models on seven features. Because the score puts 75% of its weight on precision and the graded days are calmer than the training days, the threshold was chosen to keep precision above 0.60 with high probability on calm days rather than to maximise the training score.

## Features (computed inside `predict.py`, standard library only)

All features for day D are computed from `historical_info/*_n50.info.csv` files dated ≤ D. The previous day's realised behaviour is recovered from the files themselves: D's `phi`/`plo`/`pclose` give the previous day's range, and combining them with the previous trading day's own `pclose` gives that day's exact "max move" (its label value).

| Feature | Meaning | Why |
|---|---|---|
| `log_iv` | log(vix / 100 / √252), the option-implied daily sd | The single best predictor of a stock's move size |
| `zscore` | `vix_zscore_smooth` | Implied vol relative to the whole F&O universe; also carries the market-wide level |
| `log_rng20` | log of the stock's mean high-low range over its last 20 known days | Realised volatility, complements implied |
| `rng1_over_iv` | yesterday's range / implied daily sd | Short-term surprise versus what options priced |
| `hit_rate_hist` | share of the stock's past days with a >2% move, shrunk towards 40% | Some stocks move more than their IV suggests |
| `log_vol_surge` | log(yesterday's traded value / 20-day median) | News or event flow on the stock |
| `mkt_log_rng5` | log of the median (across the 50 stocks) of each stock's last-5-day average range | How wild the whole market has been lately. The day-level move rate swings from 8% to 94%, so this matters most |

Blank values (only in the 29 practice files whose previous day is a test day; never during grading) are replaced by the stock's latest known value.

## Model (coefficients embedded in `predict.py`)

The seven features are standardised and fed to two models:

- a logistic regression on `moved` (C = 0.1);
- a ridge regression on log(`max_move_pct`) with Gaussian residuals, giving P(move) = Φ((μ − log 2) / σ). This uses the size of the move, not only the 0/1 label.

The final probability is their average. Both are linear, so the fitted model is a handful of coefficients, stored in the `MODEL` dictionary at the top of `predict.py`; `predict.py` is a single self-contained file that uses the standard library only.

Training uses the 68 non-masked training dates (3,400 rows). For the masked dates, the blanked `pclose` (the close of a test day) is recovered from the next day's `phi`/`plo` and the masked day's own up/down move in `train_labels.csv`. That close was public before the next day's open, and recovering it makes the previous-day features as complete in training as they are during grading. Each training row's features are built exactly as at prediction time, from files dated ≤ that row's date.

## Validation and threshold (training dates only)

Out-of-fold probabilities come from 8-fold cross-validation grouped by date (random date folds, which matches the official random split), repeated with 5 seeds. The out-of-fold AUC is 0.731.

The README warns that the graded days are calmer (about 34% vs 41% move) and that precision drops on them. I simulated this with training days only, drawing many 41-day subsets of training days whose move rate is 33–36%. As a check on the simulation, the template `predict.py` gets a median precision of 0.53 on these subsets, the same as the 0.533 the README reports for it on the graded days. The threshold maximises E[score × 1(precision > 0.60)] over the simulated calm subsets:

| Threshold | Train OOF precision | Train OOF recall | Calm sets: median precision | Calm sets: P(fail) | Calm sets: median score |
|---|---|---|---|---|---|
| 0.60 | 0.688 | 0.352 | 0.588 | 65% | 0.669 |
| 0.65 | 0.721 | 0.277 | 0.617 | 33% | 0.633 |
| 0.70 | 0.743 | 0.206 | 0.645 | 13% | 0.587 |
| **0.73 (chosen)** | **0.760** | **0.167** | **0.669** | **5%** | **0.552** |
| 0.75 | 0.762 | 0.140 | 0.676 | 3% | 0.525 |

Lower thresholds score better when they pass, but on calm days they often fail the 0.60 precision bar. The threshold is a single number (`MODEL['threshold']` in `predict.py`) if a different trade-off is wanted.

## Results

- Practice run, `python evaluator/run_evaluation.py .` (training dates, in-sample): precision 0.762, recall 0.165, score 0.633, PASS.
- Grading run, `--data evaluator/data`, executed once after the model and threshold were frozen and not used for any change: precision 0.729, recall 0.137, score 0.593, PASS.

## What I tried that did not help (cross-validated on training dates)

- **All 24 candidate features** (IV momentum vs 1m/3m averages, previous-day return and max move, market-level IV, market share of >2% movers yesterday, market IV change, gap days, and others) in one regularised logistic regression: OOF AUC 0.713 vs 0.727 for the compact set under the same setup. Forward selection by OOF log-loss kept the compact set.
- **Gradient boosting** (sklearn HistGradientBoosting, shallow and heavily regularised): AUC 0.684–0.706. There are only ~68 effective independent days, and the day effect dominates.
- **Second-order interactions** in the logistic regression: no gain.
- **US overnight data**: S&P 500 closes from FRED (the US session closes 01:30–02:30 IST, before the Indian open), as last-session return, cumulative return since the previous Indian close, and 5/20-day realised vol. Day-level R² of the move rate rose only from 0.47 to 0.50, and OOF AUC fell slightly (0.728 → 0.720–0.726 depending on the variant), so it was dropped. Most of the day-to-day variation in this data is not explained by the US session.
- **A per-day cap on flags** (to spread flags across days): lower expected score.
- **A stock-only model** (no market feature): similar recall on calm days but a much higher chance of failing the precision bar.

## Limits and next steps

Within a day, ranking is hard: the model's within-day AUC (~0.67) is no better than implied vol alone, and most of its edge comes from telling wild days from calm ones. The most promising additions are a scheduled-events calendar (quarterly results dates, which the README allows, plus RBI/Fed days) for idiosyncratic moves on calm days, and pre-open signals such as GIFT Nifty or India VIX for the overnight gap.

## Files

- `predict.py`: the whole model (features, coefficients, threshold); standard library only.
- `prepare_user_historical_info.py` / `user_historical_info.csv`: the required date/name skeleton plus a weekday column; the model does not need extra data.
- `requirements.txt`: nothing is needed to run `predict.py`; it lists the packages used to fit the coefficients.

The coefficients were fitted with a separate script (`train_model.py`: feature table, grouped-by-date cross-validation, calm-day threshold search). It is not one of the requested files, and I can share it on request.

## Reproduce

```
python prepare_user_historical_info.py          # writes user_historical_info.csv
python evaluator/run_evaluation.py .            # practice: training dates
```
