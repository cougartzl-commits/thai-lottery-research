#!/usr/bin/env python3
"""泰国政府彩票 自动化统计研究系统 —— 一键复现。

用法：
  python run_all.py --csv data/your_401_draws.csv          # 使用你自己的规范化 CSV
  python run_all.py --archive data/raw/lottonumbers        # 使用 thai-lotto-archive txt 目录
可选：--n-draws 401 --holdout 120 --warmup 60 --seed 0 --null-reps 20 --quick
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from lottery.data import (TICKET_PRICE, clean, convert_txt_archive, digit_uniformity, dump_json,
                          integrity_check, read_canonical_csv, save_canonical, to_arrays)
from lottery.experiment import leakage_test, nested_walk_forward, run_pipeline, synthetic
from lottery.models import Features
from lottery.prizes import poisson_binomial_sf
from lottery.report import write_report

ROOT = Path(__file__).resolve().parent
FAMILIES = ["random", "repeat_last", "freq_window", "ewma", "cross_prize", "markov", "ml",
            "meihua", "ganzhi", "liuyao", "hybrid"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--archive", type=Path, default=ROOT / "data/raw/lottonumbers")
    ap.add_argument("--n-draws", type=int, default=401)
    ap.add_argument("--holdout", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--null-reps", type=int, default=20)
    ap.add_argument("--nested-start", type=int, default=120)
    ap.add_argument("--nested-block", type=int, default=24)
    ap.add_argument("--quick", action="store_true", help="少量试验，仅用于检查流程")
    ap.add_argument("--out", type=Path, default=ROOT / "results/round1")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log_lines = []

    def log(*x):
        s = " ".join(str(i) for i in x)
        print(s, flush=True)
        log_lines.append(s)

    # ------------------------------------------------------------ 1. 数据
    if a.csv:
        raw = read_canonical_csv(a.csv)
        source = str(a.csv)
    else:
        raw = convert_txt_archive(a.archive)
        source = f"thai-lotto-archive txt: {a.archive.relative_to(ROOT) if a.archive.is_relative_to(ROOT) else a.archive}"
    raw["_d"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.sort_values("_d").drop(columns="_d").reset_index(drop=True)
    raw = raw.iloc[-a.n_draws:].reset_index(drop=True)
    integ = integrity_check(raw)
    integ["uniformity"] = digit_uniformity(raw)
    df, clean_log = clean(raw)
    integ["cleaning_log"] = clean_log
    integ_after = integrity_check(df)
    integ["issue_counts_after_cleaning"] = integ_after["issue_counts"]
    dump_json(integ, out / "integrity_report.json")
    save_canonical(df, ROOT / "data/draws_clean.csv")
    log(f"数据：{source}，{len(df)} 期，{integ['date_min']} ~ {integ['date_max']}")
    log(f"完整性问题（清洗前）：{integ['issue_counts']}")
    log(f"完整性问题（清洗后）：{integ['issue_counts_after_cleaning']}")

    draws = to_arrays(df)
    n = draws.n
    idx_tune = np.arange(a.warmup, n - a.holdout)
    idx_hold = np.arange(n - a.holdout, n)
    log(f"切分：预热 0..{a.warmup-1}，调参 {idx_tune[0]}..{idx_tune[-1]}（{len(idx_tune)} 期，"
        f"{draws.dates[idx_tune[0]].date()}~{draws.dates[idx_tune[-1]].date()}），"
        f"独立验证 {idx_hold[0]}..{idx_hold[-1]}（{len(idx_hold)} 期，"
        f"{draws.dates[idx_hold[0]].date()}~{draws.dates[idx_hold[-1]].date()}）")

    q = a.quick
    trials = {"freq_window": 20 if q else 150, "ewma": 20 if q else 150, "cross_prize": 20 if q else 150,
              "markov": 20 if q else 150, "ml": 4 if q else 30, "hybrid": 20 if q else 200}

    # ------------------------------------------------------------ 2. 真实数据实验
    log("\n== 真实数据：调参（滚动）+ 独立验证 ==")
    R = run_pipeline(draws, FAMILIES, idx_tune, idx_hold, trials, seed=a.seed, log=log)
    R["records"].to_csv(out / "backtest_records.csv", index=False, encoding="utf-8-sig")
    R["trials"].to_csv(out / "optuna_trials.csv", index=False, encoding="utf-8-sig")
    R["summary"].to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"draw_date": draws.dates.strftime("%Y-%m-%d"), "p0_any_prize": R["p0"],
                  "ev0_baht": R["ev0"]}).to_csv(out / "baseline_probability.csv", index=False)

    # ------------------------------------------------------------ 3. 防泄漏检验
    log("\n== 防未来数据泄漏检验（篡改第 t 期及以后的开奖结果，预测必须不变）==")
    rng = np.random.default_rng(a.seed)
    leak = {}
    for fam in FAMILIES:
        ts = rng.choice(idx_hold, 2 if fam == "ml" else 6, replace=False)
        leak[fam] = leakage_test(draws, fam, R["best"][fam], ts, seed=a.seed)
        log(f"  {fam:12s} {'通过' if leak[fam] else '失败!!'}")

    # ------------------------------------------------------------ 4. 统计功效
    p0h = R["p0"][idx_hold]
    m = len(FAMILIES)
    k_crit = next(k for k in range(len(idx_hold) + 1) if poisson_binomial_sf(k, p0h) < 0.05 / m)
    power = {pt: float(binom.sf(k_crit - 1, len(idx_hold), pt)) for pt in (0.02, 0.03, 0.05)}
    log(f"\n功效：验证集 {len(idx_hold)} 期，基线均值 {p0h.mean():.4%}；Bonferroni 显著需 ≥{k_crit} 次命中；"
        f"真实命中率 2%/3%/5% 时的检出功效 = {power[0.02]:.2f}/{power[0.03]:.2f}/{power[0.05]:.2f}")

    # ------------------------------------------------------------ 5. 零假设校准（纯随机合成数据）
    log(f"\n== 零假设校准：{a.null_reps} 套纯随机合成数据，走完全相同的调参与验证流程 ==")
    cheap = [f for f in FAMILIES if f != "ml"]
    null_trials = {k: max(10, v // 3) for k, v in trials.items()}
    null_rows = []
    bases = R["F"].bases
    for r in range(a.null_reps):
        syn = synthetic(draws, np.random.default_rng(1000 + r))
        Rs = run_pipeline_with_bases(syn, cheap, idx_tune, idx_hold, null_trials, bases, seed=r)
        S = Rs["summary"]
        for _, row in S.iterrows():
            null_rows.append({"rep": r, "model": row["model"], "tune_rate": row["tune_rate"],
                              "hold_rate": row["hold_rate"], "hold_p_value": row["hold_p_value"],
                              "hold_p_holm": row["hold_p_holm"]})
        log(f"  rep {r:2d}: 调参集最优 {S['tune_rate'].max():.2%}（{S.loc[S['tune_rate'].idxmax(),'model']}），"
            f"对应验证 {S.loc[S['tune_rate'].idxmax(),'hold_rate']:.2%}；验证集≥5%的模型数 {(S['hold_rate']>=0.05).sum()}")
    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(out / "null_calibration.csv", index=False)

    # ------------------------------------------------------------ 6. 阳性对照（植入可学习的偏差）
    log("\n== 阳性对照：在合成数据的“后两位”中植入偏差，检验系统能否发现真实规律 ==")
    pos_rows = []
    for prob in (0.06, 0.03):
        syn = synthetic(draws, np.random.default_rng(777), plant_two=37, plant_prob=prob)
        Rs = run_pipeline_with_bases(syn, ["random", "freq_window", "ewma", "markov", "meihua"],
                                     idx_tune, idx_hold, null_trials, bases, seed=a.seed, log=lambda *x: None)
        for _, row in Rs["summary"].iterrows():
            pos_rows.append({"plant_prob": prob, **row[["model", "tune_rate", "hold_hits", "hold_n", "hold_rate",
                                                        "hold_baseline_rate", "hold_p_value", "hold_p_holm",
                                                        "params"]].to_dict()})
            log(f"  植入概率 {prob:.0%}  {row['model']:12s} 验证 {row['hold_rate']:.2%}  Holm p={row['hold_p_holm']:.4f}")
    pos_df = pd.DataFrame(pos_rows)
    pos_df.to_csv(out / "positive_control.csv", index=False)

    # ------------------------------------------------------------ 7. 二次分析：嵌套滚动重调参
    log(f"\n== 二次分析：嵌套滚动重调参（第 {a.nested_start} 期起，每 {a.nested_block} 期用过去数据重新调参）==")
    nested_trials = {k: max(5, v // 3) for k, v in trials.items()}
    nested_trials["ml"] = 3 if q else 6
    NS, NR = nested_walk_forward(draws, FAMILIES, a.nested_start, a.warmup, a.nested_block, nested_trials,
                                 seed=a.seed, log=log, F=R["F"])
    NS.to_csv(out / "nested_summary.csv", index=False, encoding="utf-8-sig")
    NR.to_csv(out / "nested_records.csv", index=False, encoding="utf-8-sig")
    k2 = next(k for k in range(NS["n"].iloc[0] + 1)
              if poisson_binomial_sf(k, R["p0"][a.nested_start:]) < 0.05 / m)
    power2 = {pt: float(binom.sf(k2 - 1, int(NS["n"].iloc[0]), pt)) for pt in (0.02, 0.03, 0.05)}
    log(f"  嵌套分析功效：需 ≥{k2} 次命中；真实 2%/3%/5% 时检出功效 = "
        f"{power2[0.02]:.2f}/{power2[0.03]:.2f}/{power2[0.05]:.2f}")

    meta = dict(source=source, nested=dict(start=a.nested_start, block=a.nested_block, trials=nested_trials,
                                           k_crit=k2, power=power2,
                                           dates=[str(draws.dates[a.nested_start].date()), str(draws.dates[-1].date())]), n=n, warmup=a.warmup, idx_tune=[int(idx_tune[0]), int(idx_tune[-1])],
                idx_hold=[int(idx_hold[0]), int(idx_hold[-1])],
                tune_dates=[str(draws.dates[idx_tune[0]].date()), str(draws.dates[idx_tune[-1]].date())],
                hold_dates=[str(draws.dates[idx_hold[0]].date()), str(draws.dates[idx_hold[-1]].date())],
                trials=trials, null_reps=a.null_reps, leakage=leak, k_crit=k_crit, power=power,
                p0_mean_all=float(R["p0"].mean()), p0_mean_hold=float(p0h.mean()),
                ev0_mean=float(R["ev0"].mean()), ticket_price=TICKET_PRICE, seed=a.seed,
                runtime_sec=round(time.time() - t_start), best_params=R["best"])
    dump_json(meta, out / "run_meta.json")
    write_report(ROOT / "reports/REPORT_round1.md", meta, integ, R["summary"], null_df, pos_df, R["records"], NS, NR)
    (out / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\n完成，用时 {time.time()-t_start:.0f}s。报告：REPORT.md，结果目录：{out}")


def rebuild_report(out=ROOT / "results/round1"):
    """只根据 results/ 中已保存的结果重新生成 REPORT.md（不重跑实验）。"""
    import json as _j
    meta = _j.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    integ = _j.loads((out / "integrity_report.json").read_text(encoding="utf-8"))
    rd = lambda f: pd.read_csv(out / f, dtype={"predicted": str, "actual_first": str, "actual_two": str})
    write_report(ROOT / "reports/REPORT_round1.md", meta, integ, rd("summary.csv"), rd("null_calibration.csv"),
                 rd("positive_control.csv"), rd("backtest_records.csv"), rd("nested_summary.csv"),
                 rd("nested_records.csv"))


def run_pipeline_with_bases(draws, fams, idx_tune, idx_hold, trials, bases, seed=0, log=lambda *x: None):
    """合成数据日期与真实数据相同，复用已算好的农历/干支基础量以节省时间。"""
    import lottery.experiment as ex
    orig = ex.Features

    class F2(orig):
        def __init__(self, d):
            super().__init__(d)
            self._bases = bases
    ex.Features = F2
    try:
        return run_pipeline(draws, fams, idx_tune, idx_hold, trials, seed=seed, log=log)
    finally:
        ex.Features = orig


if __name__ == "__main__":
    import sys
    if "--report-only" in sys.argv:
        rebuild_report()
    else:
        main()
