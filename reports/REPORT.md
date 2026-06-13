# WC2026 prediction — run report
_generated 2026-06-13T04:54:27.201391+00:00, live as_of 2026-06-06_

## Top 10 championship probabilities
| # | team | p_win |
|---|------|-------|
| 1 | Brazil | 14.5% |
| 2 | Argentina | 12.3% |
| 3 | Spain | 10.8% |
| 4 | France | 6.5% |
| 5 | Portugal | 5.6% |
| 6 | England | 5.6% |
| 7 | Mexico | 4.6% |
| 8 | Germany | 4.3% |
| 9 | Colombia | 3.9% |
| 10 | Netherlands | 3.5% |

## Match model (2-year holdout)
- RPS 0.16811 · log-loss 0.86357 · Brier 0.5059 · accuracy 0.59868 (n=2123)

## Backtest gate
- **wc2018**: RPS 0.20611 · log-loss 0.97301 · champion France ranked **#5** (p=0.0587) · top5 ['Brazil', 'Spain', 'Argentina', 'Germany', 'France']
- **wc2022**: RPS 0.21499 · log-loss 1.02738 · champion Argentina ranked **#2** (p=0.1263) · top5 ['Brazil', 'Argentina', 'Spain', 'Portugal', 'England']
- **mean RPS: 0.21055**

## Figures
![reports/figures/fig_champ_probs.png](figures/fig_champ_probs.png)
![reports/figures/fig_feature_effects.png](figures/fig_feature_effects.png)
![reports/figures/fig_survival.png](figures/fig_survival.png)
![reports/figures/fig_calibration.png](figures/fig_calibration.png)
![reports/figures/fig_elo_timeline.png](figures/fig_elo_timeline.png)
![reports/figures/fig_feature_corr.png](figures/fig_feature_corr.png)
![reports/figures/fig_bracket.png](figures/fig_bracket.png)