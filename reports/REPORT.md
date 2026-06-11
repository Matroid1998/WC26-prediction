# WC2026 prediction — run report
_generated 2026-06-11T05:19:38.412170+00:00, live as_of 2026-06-06_

## Top 10 championship probabilities
| # | team | p_win |
|---|------|-------|
| 1 | Brazil | 14.2% |
| 2 | Argentina | 12.5% |
| 3 | Spain | 11.2% |
| 4 | England | 6.0% |
| 5 | France | 5.8% |
| 6 | Mexico | 5.7% |
| 7 | Portugal | 5.1% |
| 8 | Germany | 4.2% |
| 9 | Colombia | 3.3% |
| 10 | United States | 3.3% |

## Match model (2-year holdout)
- RPS 0.16811 · log-loss 0.86357 · Brier 0.5059 · accuracy 0.59868 (n=2123)

## Backtest gate
- **wc2018**: RPS 0.206 · log-loss 0.9727 · champion France ranked **#5** (p=0.0581) · top5 ['Brazil', 'Spain', 'Argentina', 'Germany', 'France']
- **wc2022**: RPS 0.21526 · log-loss 1.02803 · champion Argentina ranked **#2** (p=0.1354) · top5 ['Brazil', 'Argentina', 'Spain', 'France', 'Portugal']
- **mean RPS: 0.21063**

## Figures
![reports/figures/fig_champ_probs.png](figures/fig_champ_probs.png)
![reports/figures/fig_feature_effects.png](figures/fig_feature_effects.png)
![reports/figures/fig_survival.png](figures/fig_survival.png)
![reports/figures/fig_calibration.png](figures/fig_calibration.png)
![reports/figures/fig_elo_timeline.png](figures/fig_elo_timeline.png)
![reports/figures/fig_feature_corr.png](figures/fig_feature_corr.png)