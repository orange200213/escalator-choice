"""
エスカレーター立ち位置選択モデル（離散選択 × マルチエージェントシミュレーション）

標準化モデル（ランダム効用・二項ロジット）に準拠した Python 実装:
    U_{i,j}(t) = V_{i,j}(t) + eps_{i,j}(t),   eps_{i,j}(t) ~ i.i.d. Gumbel(0, lambda)
    V_{i,j}(t) = beta_S * s_j(t) - beta_T * Q_j(t) - beta_{H,i} * I[j != h_i]

    j in {C (Convention / 慣行側), D (Deviation / 逸脱側)}
    beta_{H,i} ~ Uniform((1 - habit_spread) * beta_H_mean, (1 + habit_spread) * beta_H_mean)
"""

from __future__ import annotations

import csv
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


class Lane(str, Enum):
    """立ち位置の選択肢 j in {C, D}."""

    CONVENTION = "C"  # 慣行側（例: 大阪の右）
    DEVIATION = "D"   # 逸脱側（例: 大阪の左）


@dataclass(frozen=True)
class ModelParams:
    """シミュレーションおよび効用関数のパラメータ."""

    # 効用関数パラメータ（beta_t = 1.0 をニュメレール基準として正規化）
    beta_s: float = 0.1           # 社会規範・社会習慣の重み (beta_S >= 0)
    beta_t: float = 1.0           # 待ち時間の重み (beta_T = 1.0 固定)
    beta_h_mean: float = 0.0      # 個人習慣強度の平均 (bar{beta}_H >= 0)
    habit_spread: float = 0.5     # 個人差の相対幅（0.5 -> 平均の 0.5〜1.5 倍の一様分布）
    noise_scale: float = 0.4      # ガンベル誤差のスケールパラメータ (lambda > 0)

    # 初期条件・流入設定
    n_passengers: int = 70        # 生成する旅客総数
    init_conv_riders: int = 0     # 初期の慣行側乗車人数（標準設定では最大9人）
    init_dev_riders: int = 0      # 初期の逸脱側乗車人数

    # 時間・空間スケール（1ステップ = 0.1秒）
    dt_sec: float = 0.1
    escalator_steps: int = 20             # エスカレーター総段数
    escalator_move_interval: int = 8      # 1段上昇する間隔（ステップ）= 0.8秒
    boarding_clearance_steps: int = 2     # 乗り口で空いている必要がある段数（0, 1段目）
    walk_to_decision_steps: int = 30      # 入口からレーン意思決定地点までの歩数
    walk_to_queue_steps: int = 55         # 入口から乗車待機列までの歩数
    arrival_interval: int = 3             # 旅客の到着間隔（ステップ）= 0.3秒
    max_steps: int = 20_000               # 暴走防止の最大ステップ数
    min_riders_for_peak_share: int = 5    # peak_dev_share 集計時の最小乗車人数

    p0: float = 0.0
    queue_mode: str = "visible"

    def __post_init__(self) -> None:
        if not (0 <= self.p0 <= 1 and self.queue_mode in ("visible", "fixed20")):
            raise ValueError("Invalid p0 or queue_mode")
        if self.noise_scale <= 0:
            raise ValueError("noise_scale (lambda) must be strictly positive.")
        if self.beta_s < 0 or self.beta_h_mean < 0 or self.beta_t < 0:
            raise ValueError("beta parameters must be non-negative.")
        if not (0.0 <= self.habit_spread <= 1.0):
            raise ValueError("habit_spread must be in [0, 1].")


@dataclass(frozen=True)
class SystemState:
    """時点 t における観測可能なシステム状態."""

    step: int
    n_esc_conv: int   # N_{esc, C}(t)
    n_esc_dev: int    # N_{esc, D}(t)
    n_wait_conv: int  # N_{wait, C}(t)
    n_wait_dev: int   # N_{wait, D}(t)

    p0: float = 0.0
    queue_mode: str = "visible"

    @property
    def n_esc_total(self) -> int:
        return self.n_esc_conv + self.n_esc_dev

    @property
    def n_vis(self) -> int:
        """視界内の全人数 N_{vis}(t) = 乗車中 + 待機中."""
        return self.n_esc_conv + self.n_esc_dev + self.n_wait_conv + self.n_wait_dev

    @property
    def p_dev(self) -> float:
        """エスカレーター上の逸脱率 p(t) in [0, 1]."""
        if self.n_esc_total == 0:
            return self.p0
        return self.n_esc_dev / self.n_esc_total

    def social_share(self, lane: Lane) -> float:
        """社会規範項の割合 s_j(t): s_D(t) = p(t), s_C(t) = 1 - p(t)."""
        return self.p_dev if lane is Lane.DEVIATION else (1.0 - self.p_dev)

    def normalized_queue(self, lane: Lane) -> float:
        """正規化待ち列長 Q_j(t) = N_{wait, j}(t) / max(1, N_{vis}(t))."""
        denom = 20 if self.queue_mode == "fixed20" else max(1, self.n_vis)
        wait = self.n_wait_dev if lane is Lane.DEVIATION else self.n_wait_conv
        return wait / denom


@dataclass
class Passenger:
    """ホームを歩行し、レーンを選択して待機・乗車するエージェント."""

    agent_id: int
    beta_h_i: float
    habit_lane: Lane = Lane.CONVENTION
    position: int = 0
    chosen_lane: Optional[Lane] = None
    in_queue: bool = False


@dataclass(frozen=True)
class SimulationResult:
    """1回のシミュレーション実行結果（CSV出力・統計集計用）."""

    seed: int
    beta_s: float
    beta_t: float
    beta_h_mean: float
    noise_scale: float
    n_passengers: int
    init_conv_riders: int
    init_dev_riders: int
    total_steps: int
    total_time_sec: float
    n_decided: int
    n_chose_dev: int
    adoption_rate: float      # 累積逸脱採用率 (n_chose_dev / n_decided)
    max_wait_conv: int        # 慣行側待機列の最大長
    max_wait_dev: int         # 逸脱側待機列の最大長
    n_boarded: int            # 総乗車人数
    p0: float
    queue_mode: str
    peak_dev_share: float     # 乗車人数 >= 5 のときの逸脱率最大値 [0, 1]


def deterministic_utility(
    lane: Lane,
    state: SystemState,
    params: ModelParams,
    beta_h_i: float,
    habit_lane: Lane = Lane.CONVENTION,
) -> float:
    """確定効用 V_{i,j}(t) = beta_S * s_j(t) - beta_T * Q_j(t) - beta_{H,i} * I[j != h_i]."""
    social_term = params.beta_s * state.social_share(lane)
    wait_term = params.beta_t * state.normalized_queue(lane)
    habit_cost = beta_h_i if lane is not habit_lane else 0.0
    return social_term - wait_term - habit_cost


def deviation_choice_probability(
    state: SystemState,
    params: ModelParams,
    beta_h_i: float,
    habit_lane: Lane = Lane.CONVENTION,
) -> float:
    """二項ロジットによる逸脱側 D の選択確率 P_i(D | t)."""
    v_dev = deterministic_utility(Lane.DEVIATION, state, params, beta_h_i, habit_lane)
    v_conv = deterministic_utility(Lane.CONVENTION, state, params, beta_h_i, habit_lane)
    scaled_diff = max(-40.0, min(40.0, (v_dev - v_conv) / params.noise_scale))
    return 1.0 / (1.0 + math.exp(-scaled_diff))


class EscalatorSimulation:
    """エスカレーター立ち位置選択の離散時間シミュレーション."""

    def __init__(
        self,
        params: ModelParams,
        seed: int = 0,
        record_history: bool = False,
    ) -> None:
        self.params = params
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.record_history = record_history

        # 空間状態: 歩行中旅客、レーン別FIFO待機列、エスカレーター乗車中の段位置リスト
        self.walking: list[Passenger] = []
        self.queues: dict[Lane, deque[Passenger]] = {
            Lane.CONVENTION: deque(),
            Lane.DEVIATION: deque(),
        }
        self.riders: dict[Lane, list[int]] = {
            Lane.CONVENTION: [],
            Lane.DEVIATION: [],
        }

        # 集計カウンタ
        self.step_count: int = 0
        self.n_born: int = 0
        self.n_boarded: int = 0
        self.n_decided: int = 0
        self.n_chose_dev: int = 0
        self.max_wait_conv: int = 0
        self.max_wait_dev: int = 0
        self.peak_dev_share: float = 0.0
        self.history: list[SystemState] = []

        self._seed_initial_riders()

    def _seed_initial_riders(self) -> None:
        """初期立ち客を乗り口（0, 1段目）を空けて奥側へ配置する."""
        gap = self.params.boarding_clearance_steps
        slots = list(range(gap, self.params.escalator_steps, gap))
        for lane, n in zip(Lane, (self.params.init_conv_riders, self.params.init_dev_riders)):
            if not 0 <= n <= len(slots):
                raise ValueError("Initial count exceeds available slots")
            self.riders[lane] = slots[:n]

    def _observe_state(self) -> SystemState:
        """現在ステップのシステム状態を観測し、最大値指標を更新する."""
        state = SystemState(p0=self.params.p0, queue_mode=self.params.queue_mode,
            step=self.step_count,
            n_esc_conv=len(self.riders[Lane.CONVENTION]),
            n_esc_dev=len(self.riders[Lane.DEVIATION]),
            n_wait_conv=len(self.queues[Lane.CONVENTION]),
            n_wait_dev=len(self.queues[Lane.DEVIATION]),
        )
        self.max_wait_conv = max(self.max_wait_conv, state.n_wait_conv)
        self.max_wait_dev = max(self.max_wait_dev, state.n_wait_dev)
        if state.n_esc_total >= self.params.min_riders_for_peak_share:
            self.peak_dev_share = max(self.peak_dev_share, state.p_dev)
        if self.record_history:
            self.history.append(state)
        return state

    def _advance_escalator(self) -> None:
        """エスカレーター上の乗客を1段上昇させ、最上段を超えた乗客を降車させる."""
        limit = self.params.escalator_steps
        for lane in (Lane.CONVENTION, Lane.DEVIATION):
            self.riders[lane] = [pos + 1 for pos in self.riders[lane] if pos + 1 < limit]

    def _spawn_passenger(self) -> None:
        """新規旅客をホーム入口に生成し、個人の習慣強度 beta_{H,i} を抽選する."""
        low = (1.0 - self.params.habit_spread) * self.params.beta_h_mean
        high = (1.0 + self.params.habit_spread) * self.params.beta_h_mean
        beta_h_i = float(self.rng.uniform(low, high)) if self.params.beta_h_mean > 0 else 0.0

        self.walking.append(
            Passenger(
                agent_id=self.n_born,
                beta_h_i=beta_h_i,
                habit_lane=Lane.CONVENTION,
            )
        )
        self.n_born += 1

    def _update_walking_passengers(self, state: SystemState) -> None:
        """歩行中の旅客を更新する（意思決定地点でロジット選択、待機列到達でキューへ編入）."""
        still_walking: list[Passenger] = []
        # 同一ステップ内の順序バイアスを防ぐためランダム順で処理
        order = self.rng.permutation(len(self.walking)) if self.walking else []

        for idx in order:
            p = self.walking[int(idx)]
            if p.chosen_lane is None and p.position >= self.params.walk_to_decision_steps:
                prob_dev = deviation_choice_probability(
                    state=state,
                    params=self.params,
                    beta_h_i=p.beta_h_i,
                    habit_lane=p.habit_lane,
                )
                self.n_decided += 1
                if self.rng.random() < prob_dev:
                    p.chosen_lane = Lane.DEVIATION
                    self.n_chose_dev += 1
                else:
                    p.chosen_lane = Lane.CONVENTION

            p.position += 1
            if p.position >= self.params.walk_to_queue_steps:
                p.in_queue = True
                lane = p.chosen_lane or Lane.CONVENTION
                self.queues[lane].append(p)
            else:
                still_walking.append(p)

        self.walking = still_walking

    def _board_from_queues(self) -> None:
        """各レーン先頭の待機客について、乗り口が空いていれば乗車させる."""
        clearance = self.params.boarding_clearance_steps
        for lane in (Lane.CONVENTION, Lane.DEVIATION):
            if not self.queues[lane]:
                continue
            blocked = any(pos < clearance for pos in self.riders[lane])
            if not blocked:
                self.queues[lane].popleft()
                self.riders[lane].append(0)
                self.n_boarded += 1

    def step(self) -> None:
        """シミュレーションを1ステップ進める."""
        # 1. エスカレーターの移動（一定ステップ間隔）
        if self.step_count > 0 and self.step_count % self.params.escalator_move_interval == 0:
            self._advance_escalator()

        # 2. 現在のシステム状態を観測
        state = self._observe_state()

        # 3. 歩行中旅客の意思決定・移動と、待機列からの乗車
        self._update_walking_passengers(state)
        self._board_from_queues()

        # 4. 新規旅客の到着
        if (
            self.n_born < self.params.n_passengers
            and self.step_count % self.params.arrival_interval == 0
        ):
            self._spawn_passenger()

        self.step_count += 1

    def run(self) -> SimulationResult:
        """終了条件（全員乗車 または 最大ステップ到達）まで実行し結果を返す."""
        while self.n_boarded < self.params.n_passengers and self.step_count < self.params.max_steps:
            self.step()

        adoption_rate = (self.n_chose_dev / self.n_decided) if self.n_decided > 0 else 0.0
        return SimulationResult(p0=self.params.p0, queue_mode=self.params.queue_mode,
            seed=self.seed,
            beta_s=self.params.beta_s,
            beta_t=self.params.beta_t,
            beta_h_mean=self.params.beta_h_mean,
            noise_scale=self.params.noise_scale,
            n_passengers=self.params.n_passengers,
            init_conv_riders=self.params.init_conv_riders,
            init_dev_riders=self.params.init_dev_riders,
            total_steps=self.step_count,
            total_time_sec=round(self.step_count * self.params.dt_sec, 2),
            n_decided=self.n_decided,
            n_chose_dev=self.n_chose_dev,
            adoption_rate=adoption_rate,
            max_wait_conv=self.max_wait_conv,
            max_wait_dev=self.max_wait_dev,
            n_boarded=self.n_boarded,
            peak_dev_share=self.peak_dev_share,
        )


def run_monte_carlo(
    params: ModelParams,
    n_runs: int = 30,
    base_seed: int = 42,
) -> list[SimulationResult]:
    """同一パラメータ条件で複数シード試行を実行する."""
    return [
        EscalatorSimulation(params=params, seed=base_seed + k).run()
        for k in range(n_runs)
    ]


def summarize_results(results: Iterable[SimulationResult]) -> dict[str, float]:
    """複数回試行の主要指標について平均と標準偏差を算出する."""
    res_list = list(results)
    adopt = np.array([r.adoption_rate for r in res_list], dtype=float)
    sec = np.array([r.total_time_sec for r in res_list], dtype=float)
    conv_max = np.array([r.max_wait_conv for r in res_list], dtype=float)
    dev_max = np.array([r.max_wait_dev for r in res_list], dtype=float)
    return {
        "n_runs": float(len(res_list)),
        "adoption_rate_mean": float(adopt.mean()),
        "adoption_rate_std": float(adopt.std(ddof=1)) if len(res_list) > 1 else 0.0,
        "total_time_sec_mean": float(sec.mean()),
        "total_time_sec_std": float(sec.std(ddof=1)) if len(res_list) > 1 else 0.0,
        "max_wait_conv_mean": float(conv_max.mean()),
        "max_wait_dev_mean": float(dev_max.mean()),
    }


def save_results_csv(results: Iterable[SimulationResult], output_path: Path | str) -> None:
    """シミュレーション結果一覧を単一のCSVファイル（ヘッダ付き）に保存する."""
    rows = [asdict(r) for r in results]
    if not rows:
        return
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


