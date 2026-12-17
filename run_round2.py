#!/usr/bin/env python3
"""第二轮研究：重跑全部模型 + 加强版完整性检查 + 马尔可夫早晚期分析 + 稳定性/动态参数/组合模型 + 前瞻登记。

  python run_round2.py --csv data/user/你的401期.csv      # 用用户数据
  python run_round2.py                                    # 用公开存档最近 401 期
  python run_round2.py --quick                            # 流程检查
第一轮结果保存在 results/round1 与 reports/REPORT_round1.md，本脚本不会覆盖。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from lottery import stability as st
from lottery.data import (clean, convert_txt_archive, digit_uniformity, dump_json, integrity_check,
                          read_canonical_csv, save_canonical, to_arrays)
from lottery.experiment import nested_walk_forward, run_pipeline, synthetic, META_VARIANTS
from lottery.integrity import duplicate_audit, leading_zero_audit, missing_prize_audit, schedule_audit
from lottery.models import Features, predict
from lottery.prizes import baseline_prob, poisson_binomial_sf
from lottery.report2 import write_report2
from lottery.report3 import write_report3

ROOT = Path(__file__).resolve().parent
FAMILIES = ["random", "repeat_last", "freq_window", "ewma", "cross_prize", "markov", "ml",
            "meihua", "ganzhi", "liuyao", "hybrid"]
META_FAMS = ["meihua", "ganzhi", "liuyao"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--archive", type=Path, default=ROOT / "data/raw/lottonumbers")
    ap.add_argument("--n-draws", type=int, default=401)
    ap.add_argument("--holdout", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--nested-start", type=int, default=120)
    ap.add_argument("--must-include", default="2026-12-17")
    ap.add_argument("--expect-through", default="2026-12-17")
    ap.add_argument("--null-reps", type=int, default=30)
    ap.add_argument("--grid-null-reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round", type=int, default=2)
    ap.add_argument("--report", type=Path, default=ROOT / "REPORT.md")
    ap.add_argument("--registry", type=Path, default=ROOT / "prospective/registered_models.json")
    ap.add_argument("--next-date", default=None, help="为冻结模型生成下一期预测并写入台账（仅第三轮起）")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results/round2")
    a = ap.parse_args()
    if a.csv:
        a.csv = a.csv.resolve()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    q = a.quick
    T0 = time.time()
    logs = []

    def log(*x):
        s = " ".join(map(str, x))
        print(s, flush=True)
        logs.append(s)

    # ============================================================ 1. 数据与加强版完整性检查
    if a.csv:
        raw = read_canonical_csv(a.csv)
        source = f"user CSV: {a.csv.relative_to(ROOT) if a.csv.resolve().is_relative_to(ROOT) else a.csv}"
    else:
        raw = convert_txt_archive(a.archive)
        source = "thai-lotto-archive txt: data/raw/lottonumbers"
    n_rows_raw = None
    cross, cross_meta = None, None
    if a.csv:
        n_rows_raw = sum(1 for _ in open(a.csv, encoding="utf-8-sig")) - 1
        if a.archive.exists():
            cross, cross_meta = crosscheck(raw, convert_txt_archive(a.archive))
            cross.to_csv(out / "crosscheck_vs_archive.csv", index=False, encoding="utf-8-sig")
    raw["_d"] = pd.to_datetime(raw["date"], errors="coerce")
    n_raw = len(raw)
    raw = raw.sort_values("_d").drop(columns="_d").reset_index(drop=True).iloc[-a.n_draws:].reset_index(drop=True)
    audits = {
        "leading_zero": leading_zero_audit(raw),
        "duplicates": duplicate_audit(raw),
        "missing_prizes": missing_prize_audit(raw),
        "schedule": schedule_audit(raw, a.expect_through, [a.must_include] if a.must_include else []),
    }
    for k, v in audits.items():
        v.to_csv(out / f"integrity_{k}.csv", index=False, encoding="utf-8-sig")
    integ = integrity_check(raw)
    integ["uniformity"] = digit_uniformity(raw)
    df, clean_log = clean(raw)
    integ["cleaning_log"] = clean_log
    integ["issue_counts_after_cleaning"] = integrity_check(df)["issue_counts"]
    dump_json(integ, out / "integrity_report.json")
    save_canonical(df, out / "draws_clean.csv")
    must_ok = bool(a.must_include and (pd.to_datetime(df["date"]) == pd.Timestamp(a.must_include)).any())
    log(f"数据：{source}；原始 {n_raw} 期，取最近 {len(df)} 期：{df['date'].iloc[0]} ~ {df['date'].iloc[-1]}")
    log(f"必须包含 {a.must_include}：{'是' if must_ok else '否 —— 数据中没有这一期'}")
    log(f"前导零审计：\n{audits['leading_zero'][['prize','n_valid','n_short','share','binom_p','verdict']].to_string(index=False)}")
    log(f"重复审计：{len(audits['duplicates'])} 条；缺失奖项：{len(audits['missing_prizes'])} 条；日程异常：{len(audits['schedule'])} 条")

    draws = to_arrays(df)
    n = draws.n
    F = Features(draws)
    p0, ev0 = baseline_prob(draws)
    bases = F.bases
    idx_tune = np.arange(a.warmup, n - a.holdout)
    idx_hold = np.arange(n - a.holdout, n)
    split_date = str(draws.dates[idx_hold[0]].date())

    trials = {"freq_window": 20 if q else 150, "ewma": 20 if q else 150, "cross_prize": 20 if q else 150,
              "markov": 20 if q else 150, "ml": 4 if q else 30, "hybrid": 20 if q else 200}
    ntr = {k: max(5, v // 3) for k, v in trials.items()}
    ntr["ml"] = 3 if q else 6

    # ============================================================ 2. 重跑全部模型（与第一轮完全相同的设置）
    log("\n== 2. 重跑全部模型（第一轮设置不变）==")
    R = run_pipeline(draws, FAMILIES, idx_tune, idx_hold, trials, seed=a.seed, log=log)
    R["summary"].to_csv(out / "rerun_summary.csv", index=False, encoding="utf-8-sig")
    R["records"].to_csv(out / "rerun_backtest_records.csv", index=False, encoding="utf-8-sig")
    R["trials"].to_csv(out / "rerun_optuna_trials.csv", index=False, encoding="utf-8-sig")
    log("  -- 嵌套滚动重调参 --")
    NS, NR = nested_walk_forward(draws, FAMILIES, a.nested_start, a.warmup, 24, ntr, seed=a.seed, log=log, F=F)
    NS.to_csv(out / "rerun_nested_summary.csv", index=False, encoding="utf-8-sig")
    NR.to_csv(out / "rerun_nested_records.csv", index=False, encoding="utf-8-sig")

    # ============================================================ 3. 马尔可夫早期/近期分析
    log("\n== 3. 逐位马尔可夫：早期 vs 近期 ==")
    MA = st.markov_analysis(draws, p0, NR, split_date)
    log(f"  早期 {MA['early']['hits']}/{MA['early']['n']} = {MA['early']['rate']:.2%}，近期 {MA['late']['hits']}/{MA['late']['n']} = "
        f"{MA['late']['rate']:.2%}，Fisher p = {MA['fisher_early_vs_late_p']:.3f}")

    # ============================================================ 4. 零假设校准（嵌套流程）
    log(f"\n== 4. 零假设校准：{a.null_reps} 套随机数据 × 嵌套重调参 ==")
    cheap = [f for f in FAMILIES if f != "ml"]
    nulls = []
    for r in range(2 if q else a.null_reps):
        syn = synthetic(draws, np.random.default_rng(5000 + r))
        Fs = Features(syn); Fs._bases = bases
        S, Rr = nested_walk_forward(syn, cheap, a.nested_start, a.warmup, 24, ntr, seed=r, log=lambda *x: None, F=Fs)
        for _, row in S.iterrows():
            rr = Rr[Rr["model"] == row["model"]]
            e = rr["draw_date"] < split_date
            nulls.append(dict(rep=r, model=row["model"], rate=row["rate"], p_value=row["p_value"], p_holm=row["p_holm"],
                              early_rate=rr.loc[e, "hit_any"].astype(int).mean(),
                              late_rate=rr.loc[~e, "hit_any"].astype(int).mean()))
        Sx = pd.DataFrame(nulls)
        Sx = Sx[Sx.rep == r]
        log(f"  rep {r:2d}: 最高 {Sx['rate'].max():.2%}（{Sx.loc[Sx['rate'].idxmax(),'model']}），最小 p = {Sx['p_value'].min():.3f}")
    null_df = pd.DataFrame(nulls)
    null_df.to_csv(out / "null_nested_calibration.csv", index=False)

    # ============================================================ 5. 参数网格持续性
    log("\n== 5. 参数网格持续性（上一段好的参数，下一段还好吗？）==")
    grid = st.param_grid()
    idx_all = np.arange(a.warmup, n)
    M = st.grid_hits(draws, F, idx_all, grid)
    pers, pers_fam, Rgrid, cuts = st.persistence(M, grid)
    pers.to_csv(out / "grid_persistence.csv", index=False)
    pers_fam.to_csv(out / "grid_persistence_by_family.csv", index=False)
    pd.DataFrame([dict(family=g[0], params=json.dumps(g[1], ensure_ascii=False, sort_keys=True),
                       **{f"period{k+1}": Rgrid[j, k] for k in range(Rgrid.shape[1])},
                       overall=M[j].mean()) for j, g in enumerate(grid)]).to_csv(out / "grid_config_rates.csv", index=False)
    log(pers.to_string(index=False))
    gnull = []
    for r in range(1 if q else a.grid_null_reps):
        syn = synthetic(draws, np.random.default_rng(9000 + r))
        Fs = Features(syn); Fs._bases = bases
        Ms = st.grid_hits(syn, Fs, idx_all, grid)
        ps, *_ = st.persistence(Ms, grid)
        ps["rep"] = r
        gnull.append(ps)
    gnull = pd.concat(gnull, ignore_index=True)
    gnull.to_csv(out / "grid_persistence_null.csv", index=False)
    gcr = pd.DataFrame({"family": [g[0] for g in grid], "overall": M.mean(1)})
    grid_family_overall = {f: dict(n=int(len(g)), mean=float(g.overall.mean()), max=float(g.overall.max()))
                           for f, g in gcr.groupby("family")}
    period_dates = [(str(draws.dates[idx_all[c0]].date()), str(draws.dates[idx_all[c1 - 1]].date()))
                    for c0, c1 in zip(cuts[:-1], cuts[1:])]

    # ============================================================ 6. 动态参数（重调参频率 × 回看窗口）
    log("\n== 6. 动态参数：重调参频率 × 回看窗口 ==")
    dyn_fams = ["freq_window", "ewma", "cross_prize", "markov", "meihua", "ganzhi", "liuyao", "hybrid"]
    settings = [(blk, lb) for blk in (12, 24, 48) for lb in (None, 120)]
    if q:
        settings = [(24, None), (48, 120)]
    S2, recs2, nested_cache = [], [], {}
    for blk, lb in settings:
        tag = f"blk{blk}_{'expanding' if lb is None else f'lookback{lb}'}"
        t0 = time.time()
        res = st.nested_generic(draws, F, p0, a.nested_start, a.warmup, blk, dyn_fams, ntr, lookback=lb, seed=a.seed)
        nested_cache[tag] = res
        for fam, (idx, tk, pl) in res.items():
            H, pay, rec = st.run_records(draws, f"{fam}@{tag}", GROUPN(fam), idx, tk, pl, f"dynamic:{tag}")
            recs2.append(rec)
            S2.append(st.summarize(f"{fam}@{tag}", GROUPN(fam), idx, H, pay, p0,
                                   dict(kind="动态参数", family=fam, block=blk, lookback=lb or "expanding")))
        log(f"  {tag}: " + "  ".join(f"{r['family']} {r['rate']:.2%}" for r in S2[-len(dyn_fams):]) + f"  [{time.time()-t0:.0f}s]")

    # ============================================================ 7. 模型组合
    log("\n== 7. 模型组合 ==")
    base = nested_cache["blk24_expanding"]
    idx_n = base["markov"][0]
    blocks = sorted(set((idx_n - a.nested_start) // 24))
    ens_tk, ensm_tk, ens_pl, ensm_pl = [], [], [], []
    # 玄学 44 个变体在全部样本上的命中（它们不拟合任何数据，任一期的预测都是样本外）
    meta_tk = st.meta_all_tickets(F, idx_all)
    meta_hit = np.stack([st.hit_matrix(draws, idx_all, meta_tk[c]).any(1) for c in range(len(META_VARIANTS))])
    meta_names = [f"{f}:{json.dumps(p, sort_keys=True)}" for f, p in META_VARIANTS]
    for bi in blocks:
        b = a.nested_start + bi * 24
        idx_b = np.arange(b, min(b + 24, n))
        fp = {}
        for fam in st.DATA_FAMS:
            ii, _, pl = base[fam]
            fp[fam] = json.loads(pl[int(np.where(ii == b)[0][0])])
        ens_tk.append(st.ensemble_tickets(F, idx_b, fp))
        ens_pl += [json.dumps(fp, sort_keys=True)] * len(idx_b)
        past = idx_all < b
        best_meta = int(np.argmax(meta_hit[:, past].sum(1)))
        ensm_tk.append(st.ensemble_tickets(F, idx_b, fp, META_VARIANTS[best_meta], beta=1.0))
        ensm_pl += [json.dumps({"data": fp, "meta": meta_names[best_meta], "beta": 1.0}, sort_keys=True)] * len(idx_b)
    combos = {}
    combos["ensemble_data"] = ("纯数据", idx_n, np.concatenate(ens_tk), ens_pl)
    combos["ensemble_data+meta"] = ("数据+玄学", idx_n, np.concatenate(ensm_tk), ensm_pl)
    # 跟随领先者
    sel = idx_all >= a.nested_start
    i_m, t_m, ch_m = st.follow_the_leader(draws, F, meta_hit, idx_all, meta_tk, meta_names, a.nested_start, 24, None)
    combos["ftl_meta"] = ("玄学实验", i_m, t_m, ch_m)
    data_names = st.DATA_FAMS + ["ml"]
    data_tk = np.stack([base[f][1] for f in st.DATA_FAMS] + [NR[NR.model == "ml"]["predicted"].astype(int).to_numpy()])
    data_hit = np.stack([st.hit_matrix(draws, idx_n, data_tk[c]).any(1) for c in range(len(data_names))])
    i_d, t_d, ch_d = st.follow_the_leader(draws, F, data_hit, idx_n, data_tk, data_names, a.nested_start, 24, None)
    combos["ftl_data"] = ("纯数据", i_d, t_d, ch_d)
    all_names = data_names + meta_names + ["hybrid"]
    all_tk = np.vstack([data_tk, meta_tk[:, sel], base["hybrid"][1][None, :]])
    all_hit = np.stack([st.hit_matrix(draws, idx_n, all_tk[c]).any(1) for c in range(len(all_names))])
    i_a, t_a, ch_a = st.follow_the_leader(draws, F, all_hit, idx_n, all_tk, all_names, a.nested_start, 24, None)
    combos["ftl_all"] = ("数据+玄学", i_a, t_a, ch_a)
    for name, (grp, idx, tk, pl) in combos.items():
        H, pay, rec = st.run_records(draws, name, grp, idx, tk, pl, "combination")
        recs2.append(rec)
        S2.append(st.summarize(name, grp, idx, H, pay, p0, dict(kind="模型组合", family=name, block=24, lookback="expanding")))
        log(f"  {name:20s} {S2[-1]['hits']}/{S2[-1]['n']} = {S2[-1]['rate']:.2%}  p={S2[-1]['p_value']:.3f}")
    S2 = st.finalize(S2)
    S2.to_csv(out / "stability_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(recs2, ignore_index=True).to_csv(out / "stability_records.csv", index=False, encoding="utf-8-sig")
    log(f"  第二轮新增检验共 {len(S2)} 项；Holm 后显著：{int((S2.p_holm < 0.05).sum())} 项；可靠达 5%：{int(S2.reliable_5pct.sum())} 项")

    # ============================================================ 8. 前瞻登记
    log("\n== 8. 前瞻登记（冻结模型，只用今后的新开奖检验）==")
    last = {fam: json.loads(base[fam][2][-1]) for fam in st.DATA_FAMS}
    reg = dict(registered_on=time.strftime("%Y-%m-%d"), data_last_draw=str(draws.dates[-1].date()),
               note="模型与参数自本文件提交起冻结；只用此后的新开奖评估；每期每个模型 1 张票。",
               models={"markov": dict(family="markov", params=last["markov"]),
                       "ensemble_data": dict(family="ensemble_data", params=last),
                       "random": dict(family="random", params={})},
               evaluation=prospective_rule(float(p0[-48:].mean())))
    a.registry.parent.mkdir(exist_ok=True)
    dump_json(reg, a.registry)
    next_pred = None
    if a.next_date and a.round >= 3:
        import subprocess, sys
        args = [sys.executable, "-W", "ignore", str(ROOT / "predict_next.py"), "--date", a.next_date]
        if a.csv:
            args += ["--csv", str(a.csv)]
        res = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, check=True)
        tk = {ln.split()[1]: ln.split()[2] for ln in res.stdout.strip().splitlines()}
        next_pred = dict(date=a.next_date, tickets=tk)
        log(res.stdout.strip())
    log(json.dumps(reg["evaluation"], ensure_ascii=False))

    # ============================================================ 9. 报告
    meta = dict(source=source, n=n, n_raw=n_raw, n_rows_raw=n_rows_raw, cross=cross_meta,
                grid_family_overall=grid_family_overall, next_prediction=next_pred, round=a.round, must_include=a.must_include, must_ok=must_ok,
                date_range=[str(draws.dates[0].date()), str(draws.dates[-1].date())],
                split_date=split_date, nested_start_date=str(draws.dates[a.nested_start].date()),
                trials=trials, nested_trials=ntr, null_reps=int(null_df.rep.nunique()),
                grid_size=len(grid), grid_null_reps=int(gnull.rep.nunique()), period_dates=period_dates,
                p0_mean=float(p0.mean()), seed=a.seed, runtime_sec=round(time.time() - T0))
    dump_json(dict(meta=meta, markov=MA), out / f"round{a.round}_meta.json")
    r1 = ROOT / "results/round1"
    if a.round >= 3:
        write_report3(a.report, meta, integ, audits, R["summary"], NS, MA, null_df, pers, pers_fam, gnull,
                      S2, reg, r1, ROOT / "results/round2", pd.concat(recs2, ignore_index=True), cross)
    else:
        write_report2(a.report, meta, integ, audits, R["summary"], NS, MA, null_df, pers, pers_fam, gnull,
                      S2, reg, r1, pd.concat(recs2, ignore_index=True))
    (out / "run_log.txt").write_text("\n".join(logs), encoding="utf-8")
    log(f"\n完成，用时 {time.time()-T0:.0f}s")


def crosscheck(user: pd.DataFrame, arch: pd.DataFrame):
    """用户数据与公开存档逐期逐奖项比对（按号码集合比较，不看顺序）。
    日期不同但关键奖项完全相同的期，视为同一期的不同日期标注。"""
    from lottery.data import PRIZE_COLS
    a = arch.set_index("date")
    u = user.set_index("date")
    key = ["first", "three_first", "three_last", "two"]
    sig = lambda r: tuple(sorted(r[c].split()) for c in key).__repr__()
    a_sig = {sig(r): d for d, r in a.iterrows()}
    rows, labels, n_overlap = [], [], 0
    for d, r in u.iterrows():
        ad = d if d in a.index else a_sig.get(sig(r))
        if ad is None:
            rows.append(dict(date=d, archive_date="", prize="*", only_user="", only_archive="", note="公开存档中没有这一期"))
            continue
        n_overlap += 1
        if ad != d:
            note = {"2020-05-16": "2020-04-01 那期因新冠延期，于 2020-05-16 开奖：用户数据按原定日期标注，存档按实际开奖日期标注",
                    "2026-01-16": "1 月 16 日教师节，依规顺延至 1 月 17 日开奖；用户数据为 17 日，存档为 16 日"}.get(ad, "日期标注不同")
            labels.append(dict(user=d, archive=ad, note=note))
        for c in PRIZE_COLS:
            x, y = sorted(r[c].split()), sorted(a.loc[ad, c].split())
            if x != y:
                rows.append(dict(date=d, archive_date=ad, prize=c, only_user=" ".join(sorted(set(x) - set(y))),
                                 only_archive=" ".join(sorted(set(y) - set(x))), note=f"用户 {len(x)} 个 / 存档 {len(y)} 个"))
    df = pd.DataFrame(rows, columns=["date", "archive_date", "prize", "only_user", "only_archive", "note"])
    real = df[df.prize != "*"]
    meta = dict(n_overlap=n_overlap, n_not_in_archive=int((df.prize == "*").sum()),
                not_in_archive=df.loc[df.prize == "*", "date"].tolist(),
                n_key_diff=int(real.prize.isin(key).sum()), n_lower_diff=int((~real.prize.isin(key)).sum()),
                date_label_diffs=labels)
    return real.reset_index(drop=True), meta


def rebuild_report3(out=ROOT / "results/round3"):
    """只用 results/round3 已保存的结果重新生成第三轮 REPORT.md（不重跑实验）。"""
    J = json.loads((out / "round3_meta.json").read_text(encoding="utf-8"))
    rd = lambda f: pd.read_csv(out / f, dtype={"predicted": str, "draw_date": str, "hit_any": str, "payout_baht": str})
    audits = {k: pd.read_csv(out / f"integrity_{k}.csv", dtype=str, keep_default_na=False)
              for k in ("leading_zero", "duplicates", "missing_prizes", "schedule")}
    lz = audits["leading_zero"]
    for c in ("width", "n_valid", "n_short", "leading_zero"):
        lz[c] = lz[c].astype(int)
    for c in ("share", "binom_p"):
        lz[c] = lz[c].astype(float)
    integ = json.loads((out / "integrity_report.json").read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "prospective/registered_models.json").read_text(encoding="utf-8"))
    cross = pd.read_csv(out / "crosscheck_vs_archive.csv", dtype=str) if (out / "crosscheck_vs_archive.csv").exists() else None
    write_report3(ROOT / "REPORT.md", J["meta"], integ, audits, rd("rerun_summary.csv"), rd("rerun_nested_summary.csv"),
                  J["markov"], rd("null_nested_calibration.csv"), rd("grid_persistence.csv"),
                  rd("grid_persistence_by_family.csv"), rd("grid_persistence_null.csv"), rd("stability_summary.csv"),
                  reg, ROOT / "results/round1", ROOT / "results/round2", rd("stability_records.csv"), cross)


def rebuild_report(out=ROOT / "results/round2"):
    """只用 results/round2 已保存的结果重新生成 REPORT.md。"""
    J = json.loads((out / "round2_meta.json").read_text(encoding="utf-8"))
    rd = lambda f: pd.read_csv(out / f, dtype={"predicted": str, "draw_date": str, "hit_any": str})
    audits = {k: pd.read_csv(out / f"integrity_{k}.csv", dtype=str, keep_default_na=False)
              for k in ("leading_zero", "duplicates", "missing_prizes", "schedule")}
    lz = audits["leading_zero"]
    for c in ("width", "n_valid", "n_short", "leading_zero"):
        lz[c] = lz[c].astype(int)
    for c in ("share", "binom_p"):
        lz[c] = lz[c].astype(float)
    integ = json.loads((out / "integrity_report.json").read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "prospective/registered_models.json").read_text(encoding="utf-8"))
    write_report2(ROOT / "REPORT.md", J["meta"], integ, audits, rd("rerun_summary.csv"), rd("rerun_nested_summary.csv"),
                  J["markov"], rd("null_nested_calibration.csv"), rd("grid_persistence.csv"),
                  rd("grid_persistence_by_family.csv"), rd("grid_persistence_null.csv"), rd("stability_summary.csv"),
                  reg, ROOT / "results/round1", rd("stability_records.csv"))


def prospective_rule(p0):
    """预先登记的判定规则：未来 48 期（约两年），单一检验，单侧 α=0.05。"""
    from lottery.prizes import poisson_binomial_sf as sf
    out = {}
    for n in (48, 96):
        k = next(k for k in range(n + 1) if sf(k, np.full(n, p0)) < 0.05)
        out[n] = dict(n_future_draws=n, hits_needed_for_p_lt_0_05=k, hits_needed_for_5pct=int(np.ceil(0.05 * n)),
                      power_if_true_rate_5pct=float(binom.sf(k - 1, n, 0.05)),
                      power_if_true_rate_3pct=float(binom.sf(k - 1, n, 0.03)))
    a, b = out[48], out[96]
    return dict(baseline=p0, **a, final=b,
                rule=f"主要检验在未来 96 期（约 4 年）完成：马尔可夫命中 ≥{b['hits_needed_for_p_lt_0_05']} 期才算显著优于随机"
                     f"（单一预先指定检验，单侧 α=0.05）；48 期时做一次中期观察（≥{a['hits_needed_for_p_lt_0_05']} 期），不据此下结论。")


def GROUPN(fam):
    from lottery.models import GROUP
    return GROUP[fam]


if __name__ == "__main__":
    import sys
    if "--report-only" in sys.argv and "3" in sys.argv:
        rebuild_report3()
    elif "--report-only" in sys.argv:
        rebuild_report()
    else:
        main()
