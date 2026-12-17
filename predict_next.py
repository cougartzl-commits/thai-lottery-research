#!/usr/bin/env python3
"""前瞻预测：用冻结的模型（prospective/registered_models.json）为下一期生成号码，并追加到台账。

  python predict_next.py --csv data/user/最新数据.csv --date 2027-01-01
  python predict_next.py --score --csv data/user/最新数据.csv     # 用已开奖结果给台账打分

规则：每期每个模型 1 张票；参数冻结不再调整；预测须在开奖前提交到 GitHub。
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from lottery.data import clean, convert_txt_archive, fmt6, read_canonical_csv, to_arrays
from lottery.models import Features, predict
from lottery.prizes import PRIZE_ORDER, hit_matrix, payout
from lottery.stability import ensemble_tickets

ROOT = Path(__file__).resolve().parent
REG = ROOT / "prospective/registered_models.json"
LEDGER = ROOT / "prospective/ledger.csv"


def load(a):
    raw = read_canonical_csv(a.csv) if a.csv else convert_txt_archive(ROOT / "data/raw/lottonumbers")
    df, _ = clean(raw)
    return df


def with_target_row(d, date):
    """在末尾追加目标期（结果未知，用占位值）。模型只使用目标期之前的数据，占位值不会被读取。"""
    def app(x, fill):
        return np.vstack([x, np.full((1, x.shape[1]), fill)]) if x.ndim == 2 else np.append(x, fill)
    six = {c: app(v, -1) for c, v in d.six.items()}
    return replace(d, dates=d.dates.append(pd.DatetimeIndex([pd.Timestamp(date)])), six=six,
                   three_first=app(d.three_first, -1), three_last=app(d.three_last, -1),
                   two=app(d.two, 0), has_six_lower=np.append(d.has_six_lower, False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--date", help="目标开奖日期 YYYY-MM-DD")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    reg = json.loads(REG.read_text(encoding="utf-8"))
    d = to_arrays(load(a))

    if a.score:
        led = pd.read_csv(LEDGER, dtype=str)
        dates = d.dates.strftime("%Y-%m-%d")
        for i, r in led.iterrows():
            if r.get("scored") == "1":
                continue
            # 优先按日期匹配；若实际开奖日与登记的预计日期不同，取“数据最后一期”之后的第一期
            if r["draw_date"] in set(dates):
                t = int(np.where(dates == r["draw_date"])[0][0])
            else:
                after = np.where(d.dates > pd.Timestamp(r["data_last_draw"]))[0]
                if not len(after):
                    continue
                t = int(after[0])
                led.loc[i, "actual_draw_date"] = dates[t]
            H = hit_matrix(d, np.array([t]), np.array([int(r["predicted"])]))
            led.loc[i, "hit_any"] = str(int(H.any()))
            led.loc[i, "prizes_hit"] = "|".join(c for j, c in enumerate(PRIZE_ORDER) if H[0, j])
            led.loc[i, "payout_baht"] = str(int(payout(H)[0]))
            led.loc[i, "scored"] = "1"
        led.to_csv(LEDGER, index=False)
        s = led[led.scored == "1"]
        for m, g in s.groupby("model"):
            print(f"{m}: {g.hit_any.astype(int).sum()}/{len(g)}")
        return

    if not a.date:
        raise SystemExit("请用 --date 指定目标开奖日期")
    if pd.Timestamp(a.date) <= d.dates[-1]:
        raise SystemExit("目标日期必须晚于数据中的最后一期")
    d2 = with_target_row(d, a.date)
    F = Features(d2)
    t = np.array([d2.n - 1])
    rows = []
    for name, m in reg["models"].items():
        if m["family"] == "ensemble_data":
            tk = ensemble_tickets(F, t, m["params"])[0]
        else:
            tk = predict(m["family"], F, t, m["params"])[0]
        rows.append(dict(draw_date=a.date, model=name, predicted=fmt6(tk),
                         data_last_draw=str(d.dates[-1].date()), hit_any="", prizes_hit="", payout_baht="", scored="0"))
        print(f"{a.date}  {name:15s} {fmt6(tk)}")
    led = pd.read_csv(LEDGER, dtype=str) if LEDGER.exists() else pd.DataFrame()
    led = pd.concat([led, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(["draw_date", "model"], keep="first")
    led.to_csv(LEDGER, index=False)


if __name__ == "__main__":
    main()
