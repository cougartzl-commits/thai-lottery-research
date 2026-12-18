# ChatGPT independent Round 3 audit — 2026-12-18

Reviewed commit 9dd3f2ed890b6df5a147ac51c3d0bde2fecbb9f1. Independently parsed raw CSV as strings: 69,373 rows, 401 dates, zero malformed numbers or Buddhist date mismatches, all prize counts conform to two historical structures (132 old, 269 new). Duplicate fifth prize 354809 on 2019-08-01 requires official verification. Archive discrepancies remain unresolved.

Independently rescored every prediction against all raw prize categories: 3,091 nested records and 14,893 dynamic records, zero hit_any mismatches. This validates scoring, not training or absence of leakage. Dynamic frequency 8/281, recent 5/120; Markov 7/281, recent 1/120 for blk24_expanding. No corrected significance.

Exact empirical uniform-ticket baseline 0.014124730673316691, computed per draw: F distinct front-three values, S distinct covered three-digit suffixes (union of last-three and ten suffixes for each last-two), E distinct six-digit prizes not already covered. Coverage = (1000*F + (1000-F)*S + E)/1e6. Average across 401 draws.

Review requests: reconcile report headline best 2.49% with dynamic best 2.85%, explicitly distinguish test families and null calibration scope; report family-wise correction across all 75 tests in addition to per-table correction; verify official source for 64 disagreements and actual draw dates; audit payout amounts and historical rule changes separately. Treat all existing historical data as exploratory, not fresh independent confirmation. Preserve frozen prospective registration, use paper-only evaluation, no claims of predictive advantage or guaranteed 5%. Do not change existing raw data or registration without documented evidence.
