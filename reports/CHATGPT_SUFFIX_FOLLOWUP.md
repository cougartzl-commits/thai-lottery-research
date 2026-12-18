# Independent suffix follow-up — 2026-12-18

Raw CSV: 401 draws. Suffix 06 counts: 2/24, 4/60, 5/120, 9/401. Suffix 08: 1/24, 1/60, 2/120, 5/401. Suffix 79: 11/401. Binomial upper tails under p=.01: 06 recent 5/120 p=.0073833, 79 full 11/401 p=.0027343; both fail Bonferroni across 100 suffixes, before accounting for window search.

Exploratory walk-forward tests from index 120 through 400; each draw predicts the modal last-two suffix from prior W draws, ties choose smallest numeric suffix. W=24,60,120,expanding yielded 3,4,5,6 hits out of 281; each yielded 2/120 in final 120 draws. Dirichlet-smoothed distribution with alpha=10 per suffix has average log-score gain vs uniform of -0.00317408,-0.00468798,-0.01036944,-0.00644554 nats respectively. All negative, not evidence of predictive probability improvement. These windows were explored after reviewing historical data, not independent confirmation.

Paired comparison of published dynamic frequency blk24_lookback120 and Markov blk24_expanding: overall discordant counts 8 vs 7, overlap 0, exact two-sided McNemar p=1.0; final 120 discordant 5 vs 1, overlap 0, p=.21875. No evidence of superior model. Do not replace frozen primary prospective prediction on these results. Keep paper-only evaluation and no claims of improved future odds.
