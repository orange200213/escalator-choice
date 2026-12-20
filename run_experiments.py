"""実験4・5を再現する。--all を付けると実験1〜3も新しいシードで計算する。"""

import argparse
import csv
from dataclasses import asdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from escalator_choice_model import ModelParams, run_monte_carlo, summarize_results

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"
# 両側95%信頼区間に使う t 値（自由度49、29）
T95 = {4: 2.009575, 5: 2.04523}


def conditions(number):
    """条件名とパラメータを返す。同じ実験の中では重複する条件を1回だけ計算する。"""
    if number == 4:
        for h, counts in [(1, range(10)), (0.5, [0, 6])]:
            for count in counts:
                yield f"{h}_{count}", ModelParams(
                    beta_s=1.5, beta_h_mean=h, init_dev_riders=count
                )
    elif number == 5:
        changes = {
            "base": {},
            "low": {"noise_scale": 0.2},
            "high": {"noise_scale": 0.8},
            "neutral": {"p0": 0.5},
            "fixed": {"queue_mode": "fixed20"},
        }
        for label, options in changes.items():
            for i in range(7):
                yield f"{label}_{i}", ModelParams(beta_s=i / 2, **options)
        for n in (50, 70, 150):
            yield f"N{n}", ModelParams(beta_s=1.5, beta_h_mean=1, n_passengers=n)
    else:
        raise ValueError(number)


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def repeat(number):
    n = {4: 50, 5: 30}[number]
    runs, summary = [], []
    for group, params in conditions(number):
        results = run_monte_carlo(params, n, base_seed=42)
        rates = [100 * r.adoption_rate for r in results]
        runs.extend({"group": group, **asdict(r)} for r in results)
        summary.append({
            "group": group,
            "n": n,
            "mean_pct": mean(rates),
            "sd_pp": stdev(rates),
            "ci_half_pp": T95[number] * stdev(rates) / sqrt(n),
            "time_s": mean(r.total_time_sec for r in results),
        })
    save(f"exp{number}_runs.csv", runs)
    save(f"exp{number}_summary.csv", summary)
    print(f"実験{number}　{len(runs)} 試行を保存しました。", flush=True)


def new_trials():
    """実験1〜3は元のシードが不明。新しい試行は論文の集計値と分けて保存する。"""
    with (DATA / "experiment_summary.csv").open(encoding="utf-8-sig") as stream:
        settings = list(csv.DictReader(stream))
    runs, summary = [], []
    seed = 100000
    for row in settings:
        params = ModelParams(
            beta_s=float(row["beta_s"]),
            beta_t=float(row["beta_t"]),
            beta_h_mean=float(row["beta_h_mean"]),
            noise_scale=float(row["noise_scale"]),
            n_passengers=int(row["n_passengers"]),
            init_dev_riders=int(row["init_dev_riders"]),
            p0=float(row["empty_p_dev"]),
            queue_mode="visible",
        )
        n = int(float(row["n_runs"]))
        results = run_monte_carlo(params, n, base_seed=seed)
        seed += n
        key = {"experiment": row["experiment"], "label": row["label"]}
        runs.extend({**key, **asdict(r)} for r in results)
        values = summarize_results(results)
        values["adoption_rate_ci95"] = 1.96 * values["adoption_rate_std"] / sqrt(n)
        summary.append({**row, **values})
    save("new_exp123_runs.csv", runs)
    save("new_exp123_summary.csv", summary)
    print(f"実験1〜3　新しいシードで {len(runs)} 試行を保存しました。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="実験1〜3も新しいシードで実行")
    args = parser.parse_args()
    repeat(4)
    repeat(5)
    if args.all:
        new_trials()
