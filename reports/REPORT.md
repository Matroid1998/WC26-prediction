# WC2026 prediction — run report
_generated 2026-06-29T19:32:54.097814+00:00, live as_of 2026-06-06_

## Top 10 championship probabilities
| # | team | p_win |
|---|------|-------|
| 1 | Argentina | 15.7% |
| 2 | Brazil | 12.7% |
| 3 | Spain | 11.7% |
| 4 | France | 6.7% |
| 5 | England | 6.7% |
| 6 | Colombia | 5.9% |
| 7 | Germany | 4.8% |
| 8 | Portugal | 4.7% |
| 9 | Mexico | 4.2% |
| 10 | Netherlands | 3.4% |

## Match model (2-year holdout)
- RPS 0.16811 · log-loss 0.86357 · Brier 0.5059 · accuracy 0.59868 (n=2123)

## Backtest gate
- **wc2018**: RPS 0.20581 · log-loss 0.97061 · champion France ranked **#5** (p=0.0607) · top5 ['Brazil', 'Spain', 'Argentina', 'Germany', 'France']
- **wc2022**: RPS 0.21507 · log-loss 1.02743 · champion Argentina ranked **#2** (p=0.1181) · top5 ['Brazil', 'Argentina', 'Spain', 'England', 'Portugal']
- **mean RPS: 0.21044**

## Figures
![reports/figures/fig_champ_probs.png](figures/fig_champ_probs.png)
![reports/figures/fig_feature_effects.png](figures/fig_feature_effects.png)
![reports/figures/fig_survival.png](figures/fig_survival.png)
![reports/figures/fig_calibration.png](figures/fig_calibration.png)
![reports/figures/fig_elo_timeline.png](figures/fig_elo_timeline.png)
![reports/figures/fig_feature_corr.png](figures/fig_feature_corr.png)
![reports/figures/fig_knockout.png](figures/fig_knockout.png)
![reports/figures/fig_path_vs_strength.png](figures/fig_path_vs_strength.png)
![reports/figures/fig_geography_fatigue.png](figures/fig_geography_fatigue.png)