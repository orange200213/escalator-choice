"""論文のCSVを確認する。--rerun で実験4・5の再計算結果も照合する。"""

import argparse
from dataclasses import asdict

import numpy as np
import pandas as pd

from run_experiments import DATA, OUT, T95, conditions


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_summary():
    table = pd.read_csv(DATA / "experiment_summary.csv", encoding="utf-8-sig")
    expected = {"exp1_baseline": (2, 100), "exp2a_beta_s": (31, 50),
                "exp2b_beta_h": (31, 50), "exp3_phase_2d": (256, 30)}
    require(set(table.experiment) == set(expected), "実験名が違います")
    for name, (groups, n) in expected.items():
        rows = table.loc[table.experiment == name]
        require(len(rows) == groups and rows.n_runs.eq(n).all(), name)
    require(table.adoption_rate_mean.between(0, 1).all(), "採用率の範囲")
    require(table.wait_mode.eq("normalized").all(), "待ち列の定義")
    np.testing.assert_allclose(table.adoption_rate_ci95,
                               1.96 * table.adoption_rate_std / np.sqrt(table.n_runs),
                               rtol=0, atol=1e-12)
    print("実験1〜3　集計表の条件数、試行数、採用率の範囲、信頼区間を確認しました。")
    return int(table.n_runs.sum())


def check_runs(number, compare):
    n = {4: 50, 5: 30}[number]
    names = [f"exp{number}_{kind}.csv" for kind in ("runs", "summary")]
    raw, table = [pd.read_csv(DATA / name) for name in names]
    summary = table.set_index("group").sort_index()
    settings = dict(conditions(number))
    require(set(raw.group) == set(summary.index) == set(settings), "条件名が違います")
    for key, part in raw.groupby("group"):
        require(sorted(part.seed) == list(range(42, 42 + n)), key)
        for col, value in asdict(settings[key]).items():
            if col in part:
                require(part[col].eq(value).all(), f"{key} {col}")
    require((raw.n_decided.eq(raw.n_passengers) & raw.n_boarded.eq(raw.n_passengers)).all(),
            "乗車人数が違います")
    np.testing.assert_allclose(raw.adoption_rate, raw.n_chose_dev / raw.n_decided,
                               rtol=0, atol=1e-12)
    rates = (100 * raw.adoption_rate).groupby(raw.group)
    stats = {"n": rates.size(), "mean_pct": rates.mean(), "sd_pp": rates.std(),
             "ci_half_pp": rates.std() * T95[number] / np.sqrt(n),
             "time_s": raw.groupby("group").total_time_sec.mean()}
    for col, values in stats.items():
        np.testing.assert_allclose(summary[col], values, rtol=0, atol=1e-10)
    print(f"実験{number}　{len(raw)} 試行と集計値を確認しました。")
    if number == 4:
        # 4条件を同じシードで対応させてから差を求める。
        a = 100 * raw.pivot(index="seed", columns="group", values="adoption_rate")
        diff = a["0.5_6"] - a["0.5_0"] - a["1_6"] + a["1_0"]
        avg = diff.mean()
        half = T95[4] * diff.std() / np.sqrt(n)
        print(f"交互作用　{avg:.1f} ポイント（95%信頼区間 {avg-half:.1f}〜{avg+half:.1f}）")
    if compare:
        for name, reference in zip(names, (raw, table)):
            if not (OUT / name).exists():
                raise FileNotFoundError("先に python run_experiments.py を実行してください。")
            pd.testing.assert_frame_equal(reference, pd.read_csv(OUT / name),
                                          check_dtype=False, rtol=0, atol=1e-10)
        print(f"実験{number}　再計算した全行が一致しました。")
    return len(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="output の実験4・5と比較")
    args = parser.parse_args()
    total = check_summary() + sum(check_runs(i, args.rerun) for i in [4, 5])
    require(total == 12720, "試行数が違います")
    print(f"合計　延べ {total:,} 試行")
