"""Phase 6a — 보고서 재료: 그림·표·신뢰구간·피처 중요도 (docs/SDD/sdd-phase6-report-assets.v1.md).

    python3 src/ml/report.py     # results/ml_v1/report/ 에 그림 5개, CSV 2개, tables.md, report_summary.json

평가 구간은 다시 열지 않는다. 평가 수치는 results/ml_v1/eval*.csv에서만 가져온다.
종료 코드: 0 성공, 1 입력 오류, 2 잠금 파일 없음, 3 eval_per_vm.csv와 eval.csv 불일치.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

if __package__ in (None, ""):  # 스크립트로 실행할 때 src/를 경로에 넣는다
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.dataset import (
    CUT1,
    CUT2,
    DEFAULT_OUT,
    DEFAULT_RESULTS,
    _atomic_write,
    content_sha256,
    file_sha256,
)
from ml.evaluate import (
    LOCK_NAME,
    MODELS_FILE_SHA256,
    ORDER,
    PHASE1_CONTENT_SHA256,
    load_models,
    predict,
)
from ml.metrics import LOAD_LABELS, load_group, mae
from ml.models import DEFAULT_MODELS_OUT

# ── 상수 (SDD §5.1) ─────────────────────────────────────────────
OUT_DIR: Path = DEFAULT_RESULTS / "report"
BOOT_B: int = 2000
BOOT_SEED: int = 42
CI_LEVEL: float = 0.95
PERM_SAMPLE: int = 200_000
PERM_REPEATS: int = 3
PERM_SEED: int = 42
CONSISTENCY_TOL: float = 1e-9
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "cpu_recent": (*(f"cpu_lag_{k}" for k in range(12)), "cpu_max_6"),
    "cpu_window": ("cpu_max_36", "cpu_max_288", "cpu_mean_36", "cpu_mean_288"),
    "seasonal": ("y_lag_288", "y_lag_576", "y_lag_2016", "y_med7"),
    "memory": ("mem_log_0", "mem_log_mean_6"),
    "disk": ("disk_r_log_0", "disk_r_log_mean_6", "disk_w_log_0", "disk_w_log_mean_6"),
    "network": ("net_rx_log_0", "net_rx_log_mean_6", "net_tx_log_0", "net_tx_log_mean_6"),
    "calendar": ("hour_sin", "hour_cos", "dow"),
    "vm_stats": ("vm_cores", "vm_cpu_mean", "vm_cpu_std", "vm_cpu_p99"),
}
FIGURES: tuple[str, ...] = (
    "fig1_vm_load_hist.png", "fig2_hourly_pattern.png", "fig3_mae_val_eval.png",
    "fig4_improvement_by_group.png", "fig5_feature_importance.png",
)
REQUIRED_RESULTS: tuple[str, ...] = (
    "dataset_summary.json", "crosscheck.json", "excluded_vms.csv", "lad_coefficients.csv",
    "models_val.csv", "models_val_by_load_group.csv", "eval.csv", "eval_by_load_group.csv",
    "eval_per_vm.csv", "eval_summary.json",
)
SDD_PATH: str = "docs/SDD/sdd-phase6-report-assets.v1.md"

# 그림 서식: 범주 색은 고정 순서(검증한 팔레트), 글자·격자는 무채색
SERIES_COLORS: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK = "#1f1f1f"
INK_2 = "#666666"
GRID = "#e7e7e7"


# ── 부트스트랩 (결정 B) ──────────────────────────────────────────
def per_vm_matrix(per_vm: pd.DataFrame, order: Sequence[str] = ORDER
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """per_vm 컬럼: vm_id, model, n_rows, mae.
    반환: (vm_ids 오름차순, weights[n_vm] = n_rows, mae[n_vm, len(order)]).
    어떤 VM에 order의 모델이 하나라도 없거나, VM 안에서 모델마다 n_rows가 다르면 ValueError."""
    order = list(order)
    sub = per_vm[per_vm["model"].isin(order)]
    m = sub.pivot(index="vm_id", columns="model", values="mae").reindex(columns=order)
    n = sub.pivot(index="vm_id", columns="model", values="n_rows").reindex(columns=order)
    if m.isna().any().any() or n.isna().any().any():
        raise ValueError("모델이 빠진 VM이 있다")
    if (n.nunique(axis=1) != 1).any():
        raise ValueError("VM 안에서 모델마다 n_rows가 다르다")
    return (m.index.to_numpy(), n.iloc[:, 0].to_numpy(dtype=np.float64),
            m.to_numpy(dtype=np.float64))


def weighted_mae(per_vm: pd.DataFrame, order: Sequence[str] = ORDER) -> pd.Series:
    """index = order, 값 = Σ n_rows·mae / Σ n_rows."""
    _, w, m = per_vm_matrix(per_vm, order)
    return pd.Series(w @ m / w.sum(), index=list(order))


def _improvement(m: np.ndarray | float, ref: np.ndarray | float) -> np.ndarray:
    """1 − m / ref. ref가 0이면 NaN (metrics._improvement와 같은 규칙)."""
    m, ref = np.asarray(m, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ref > 0, 1.0 - m / ref, np.nan)


def bootstrap_ci(per_vm: pd.DataFrame, ref: str = "B1", b: int = BOOT_B,
                 seed: int = BOOT_SEED, level: float = CI_LEVEL,
                 order: Sequence[str] = ORDER) -> pd.DataFrame:
    """결정 B. 행 순서 = order에서 ref를 뺀 순서.
    컬럼: model, n_vms, mae, improvement_vs_ref, ci_low, ci_high, vm_win_rate, vm_tie_rate."""
    order = list(order)
    _, w, m = per_vm_matrix(per_vm, order)
    n_vm, r = len(w), order.index(ref)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_vm, size=(b, n_vm))            # 모든 모델에 같은 VM 표본 (대응)
    flat = (idx + n_vm * np.arange(b)[:, None]).ravel()
    counts = np.bincount(flat, minlength=b * n_vm).reshape(b, n_vm)
    cw = counts * w                                         # 중복 뽑힌 VM은 중복 계산
    boot = cw @ m / cw.sum(axis=1, keepdims=True)           # [b, 모델]
    point = w @ m / w.sum()
    tail = round(50 * (1 - level), 10)
    rows = []
    for j, name in enumerate(order):
        if j == r:
            continue
        lo, hi = np.percentile(_improvement(boot[:, j], boot[:, r]), [tail, 100 - tail])
        rows.append({
            "model": name,
            "n_vms": n_vm,
            "mae": float(point[j]),
            "improvement_vs_ref": float(_improvement(point[j], point[r])),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "vm_win_rate": float(np.mean(m[:, j] < m[:, r])),
            "vm_tie_rate": float(np.mean(m[:, j] == m[:, r])),
        })
    return pd.DataFrame(rows)


# ── 학습 구간 탐색 (조건 4: split == "train"만) ───────────────────
def vm_load_table(df: pd.DataFrame) -> pd.DataFrame:
    """split == "train" 행의 VM별 vm_cpu_mean. 컬럼: vm_id, vm_cpu_mean, load_group."""
    tr = df.loc[df["split"] == "train", ["vm_id", "vm_cpu_mean"]]
    v = tr.groupby("vm_id", sort=True)["vm_cpu_mean"].first()
    return pd.DataFrame({"vm_id": v.index.to_numpy(), "vm_cpu_mean": v.to_numpy(dtype=np.float64),
                         "load_group": load_group(v.to_numpy())})


def hourly_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """split == "train" 행만. hour = int(ts % 86400 // 3600) (UTC, Phase 1 hour_sin/cos와 같은 기준).
    평일 = dow <= 4, 주말 = dow >= 5. 컬럼: hour(0..23), weekday_mean_y, weekend_mean_y."""
    tr = df.loc[df["split"] == "train", ["ts", "dow", "y"]]
    hour = (tr["ts"].to_numpy(dtype=np.float64) % 86400 // 3600).astype(np.int64)
    weekend = tr["dow"].to_numpy() >= 5
    y = tr["y"].to_numpy(dtype=np.float64)
    out = pd.DataFrame({"hour": np.arange(24, dtype=np.int64)})
    for name, sel in (("weekday_mean_y", ~weekend), ("weekend_mean_y", weekend)):
        out[name] = pd.Series(y[sel]).groupby(hour[sel]).mean().reindex(range(24)).to_numpy()
    return out


# ── 피처 묶음 순열 중요도 (결정 C) ───────────────────────────────
def permutation_importance_groups(
        df: pd.DataFrame,
        predict_fn: Callable[[pd.DataFrame], dict[str, np.ndarray]],
        y_col: str = "y",
        groups: Mapping[str, Sequence[str]] = FEATURE_GROUPS,
        n_sample: int = PERM_SAMPLE, repeats: int = PERM_REPEATS,
        seed: int = PERM_SEED) -> pd.DataFrame:
    """결정 C. df는 평가 대상 행(실행 시 split == "val"). 행 순서 = groups 순서 × predict_fn의 모델 순서.
    컬럼: group, model, n_features, n_rows, base_mae, delta_mae_mean, delta_mae_std."""
    rng = np.random.default_rng(seed)
    k = min(n_sample, len(df))
    idx = np.sort(rng.choice(len(df), size=k, replace=False))
    sample = df.iloc[idx].reset_index(drop=True)
    y = sample[y_col].to_numpy(dtype=np.float64)
    base_pred = predict_fn(sample)
    names = list(base_pred)
    base = {name: mae(y, base_pred[name]) for name in names}
    rows = []
    for group, cols in groups.items():
        deltas: dict[str, list[float]] = {name: [] for name in names}
        for _ in range(repeats):
            perm = rng.permutation(k)
            shuffled = sample.copy()
            for c in cols:                                  # 묶음 안의 열은 같은 perm (열 관계 유지)
                shuffled[c] = sample[c].to_numpy()[perm]
            pred = predict_fn(shuffled)
            for name in names:
                deltas[name].append(mae(y, pred[name]) - base[name])
        for name in names:
            d = np.asarray(deltas[name])
            rows.append({"group": group, "model": name, "n_features": len(cols), "n_rows": k,
                         "base_mae": base[name], "delta_mae_mean": float(d.mean()),
                         "delta_mae_std": float(d.std())})
    return pd.DataFrame(rows)


# ── 표 (SDD §5.5) ────────────────────────────────────────────────
def md_table(df: pd.DataFrame) -> str:
    """값은 이미 서식을 입힌 문자열. 출력 예: "| a | b |\\n|---|---|\\n| 1 | x |\\n"."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _f4(x: float) -> str:
    return f"{x:.4f}"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _spct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:+.1f}%"


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M UTC")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _section(no: int, title: str, source: str, table: str, note: str = "") -> str:
    body = f"### 표 {no}. {title}\n\n출처: {source}\n\n{table}"
    return body + (f"\n{note}\n" if note else "")


def build_tables(results_dir: Path, boot: pd.DataFrame, importance: pd.DataFrame) -> str:
    """§5.5의 표 7개를 순서대로 이어 붙인 tables.md 내용. results_dir의 결과 파일을 읽는다.
    boot = bootstrap_ci 결과, importance = permutation_importance_groups 결과.
    실행 시각·경과 시간을 넣지 않는다."""
    rd = Path(results_dir)
    ds = _read_json(rd / "dataset_summary.json")
    es = _read_json(rd / "eval_summary.json")
    cc = _read_json(rd / "crosscheck.json")
    val = pd.read_csv(rd / "models_val.csv").set_index("model")
    ev = pd.read_csv(rd / "eval.csv").set_index("model")
    vg = pd.read_csv(rd / "models_val_by_load_group.csv").set_index(["model", "load_group"])
    eg = pd.read_csv(rd / "eval_by_load_group.csv").set_index(["model", "load_group"])
    coef = pd.read_csv(rd / "lad_coefficients.csv")
    parts = [(
        "# Phase 6a 보고서 표\n\n"
        f"`src/ml/report.py`가 만든 파일이다. 손으로 고치지 않는다 ({SDD_PATH} §6 조건 6). "
        "MAE 단위는 CPU 사용률 %p, 개선율은 B1 대비 `1 − MAE/MAE_B1`.\n"
    )]

    t1 = pd.DataFrame([
        ["학습", f"타깃 창 끝 < {_utc(CUT1)}", f"{ds['rows']['train']:,}", f"{ds['n_vms']['train']:,}"],
        ["검증", f"t ≥ {_utc(CUT1)}, 타깃 창 끝 < {_utc(CUT2)}", f"{ds['rows']['val']:,}",
         f"{ds['n_vms']['val']:,}"],
        ["평가", f"t ≥ {_utc(CUT2)}", f"{es['n_eval_rows']:,}", f"{es['n_eval_vms']:,}"],
    ], columns=["구간", "기준", "행 수", "VM 수"])
    parts.append(_section(1, "데이터 분할", "dataset_summary.json, eval_summary.json, CUT1·CUT2",
                          md_table(t1)))

    t2 = pd.DataFrame([[
        name, _f4(val.at[name, "mae"]), _spct(val.at[name, "improvement_vs_ref"]),
        _f4(ev.at[name, "mae"]), _spct(ev.at[name, "improvement_vs_ref"]), _f4(ev.at[name, "rmse"]),
        _pct(ev.at[name, "under_rate"]), _f4(ev.at[name, "vm_median_mae"]),
    ] for name in ORDER], columns=["모델", "검증 MAE", "검증 개선율", "평가 MAE", "평가 개선율",
                                   "평가 RMSE", "평가 과소 예측 비율", "평가 VM 중앙값 MAE"])
    parts.append(_section(2, "전체 결과 (같은 행 집합)", "models_val.csv, eval.csv", md_table(t2),
                          f"검증 {int(val.at['B1', 'n_rows']):,}행, 평가 {int(ev.at['B1', 'n_rows']):,}행."))

    t3 = pd.DataFrame([[
        g, f"{int(eg.at[('B1', g), 'n_vms']):,}",
        _f4(eg.at[("B1", g), "mae"]), _f4(eg.at[("LAD", g), "mae"]), _f4(eg.at[("HGB", g), "mae"]),
        _spct(eg.at[("LAD", g), "improvement_vs_ref"]), _spct(eg.at[("HGB", g), "improvement_vs_ref"]),
        _spct(vg.at[("LAD", g), "improvement_vs_ref"]), _spct(vg.at[("HGB", g), "improvement_vs_ref"]),
    ] for g in LOAD_LABELS], columns=["부하 그룹", "평가 VM 수", "평가 B1 MAE", "평가 LAD MAE",
                                      "평가 HGB MAE", "평가 LAD 개선율", "평가 HGB 개선율",
                                      "검증 LAD 개선율", "검증 HGB 개선율"])
    parts.append(_section(3, "부하 그룹별 결과", "eval_by_load_group.csv, models_val_by_load_group.csv",
                          md_table(t3), "부하 그룹은 학습 구간 VM 평균 CPU%: lt1 < 1, 1to5 < 5, "
                          "5to20 < 20, ge20 ≥ 20."))

    t4 = pd.DataFrame([[
        r.model, f"{r.n_vms:,}", _f4(r.mae), _spct(r.improvement_vs_ref),
        f"[{_spct(r.ci_low)}, {_spct(r.ci_high)}]", _pct(r.vm_win_rate), _pct(r.vm_tie_rate),
    ] for r in boot.itertuples(index=False)],
        columns=["모델", "VM 수", "평가 MAE", "B1 대비 개선율", f"{round(CI_LEVEL * 100)}% 신뢰구간",
                 "VM 승률", "VM 동률 비율"])
    parts.append(_section(4, "VM 부트스트랩 신뢰구간 (평가)", "report/bootstrap_eval.csv", md_table(t4),
                          f"VM 단위 대응 표본 재추출 {BOOT_B}회, 시드 {BOOT_SEED}, 백분위 구간. "
                          "VM 승률 = VM별 MAE가 B1보다 작은 VM 비율."))

    names = list(dict.fromkeys(importance["model"]))
    imp = importance.set_index(["group", "model"])
    t5 = pd.DataFrame([
        [g, str(len(cols))] + [
            f"{_f4(imp.at[(g, n), 'delta_mae_mean'])} ± {_f4(imp.at[(g, n), 'delta_mae_std'])}"
            for n in ("HGB", "LAD", "Ridge") if n in names]
        for g, cols in FEATURE_GROUPS.items()
    ], columns=["피처 묶음", "피처 수"] + [f"{n} ΔMAE" for n in ("HGB", "LAD", "Ridge") if n in names])
    base = ", ".join(f"{n} {_f4(imp.xs(n, level='model')['base_mae'].iloc[0])}" for n in names)
    n_rows = int(importance["n_rows"].iloc[0])
    parts.append(_section(5, "피처 묶음 순열 중요도 (검증 구간 표본)", "report/feature_importance.csv",
                          md_table(t5), f"표본 {n_rows:,}행, 반복 {PERM_REPEATS}회(평균 ± 표준편차), "
                          f"시드 {PERM_SEED}. 섞기 전 MAE: {base}."))

    top = coef[coef["term"] != "intercept"].sort_values(
        "coef", key=np.abs, ascending=False, kind="mergesort").head(10)
    t6 = pd.DataFrame({"항": top["term"].to_numpy(), "계수": [f"{c:+.4f}" for c in top["coef"]]})
    parts.append(_section(6, "LAD 계수 상위 10 (표준화 단위, 절댓값 순)", "lad_coefficients.csv",
                          md_table(t6)))

    def q(d: dict) -> str:
        return (f"중앙값 {d['0.5']:.0f}초, 90% {d['0.9']:.0f}초, 99% {d['0.99']:.0f}초, "
                f"최대 {d['1.0']:.0f}초")

    daily = "; ".join(f"{day} {v['rows']:,}행·{v['vms']:,} VM" for day, v in es["daily"].items())
    t7 = pd.DataFrame([
        ["B1 검증 MAE (우리 / 팀원 / 상대 차이)",
         f"{_f4(cc['b1_ours'])} / {_f4(cc['b1_teammate'])} / {_spct(cc['b1_rel_diff'])}"],
        ["검증 비교 VM 수 (우리)", f"{cc['n_comparison_vms']:,}"],
        ["제외 VM 수 (사유별)", ", ".join(f"{k} {v}" for k, v in ds["excluded_vms"].items())],
        ["빈 슬롯 수 (600초 초과 공백)", f"{ds['n_empty_slots']:,}"],
        ["어제 같은 시각 어긋남 (lag_288)", q(ds["seasonal_offset_sec"]["lag_288"])],
        ["지난주 같은 시각 어긋남 (lag_2016)", q(ds["seasonal_offset_sec"]["lag_2016"])],
        ["평가 일별 행·VM 수", daily],
        ["팀원 평가 구간 개봉 여부", str(es["teammate_opened_eval"])],
        ["평가 구간 개봉 시각", str(es["lock"]["opened_at_utc"])],
    ], columns=["항목", "값"])
    parts.append(_section(7, "한계 관련 수치", "crosscheck.json, dataset_summary.json, eval_summary.json",
                          md_table(t7)))
    return "\n".join(parts)


# ── 그림 (SDD §5.4) ──────────────────────────────────────────────
def _axes(title: str) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _label(ax: plt.Axes, x: str, y: str) -> None:
    ax.set_xlabel(x, color=INK_2, fontsize=9)
    ax.set_ylabel(y, color=INK_2, fontsize=9)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    _atomic_write(path, lambda f: fig.savefig(f, format="png", dpi=150, metadata={"Software": None}))
    plt.close(fig)


def _legend(ax: plt.Axes, **kw) -> None:
    leg = ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, **kw)
    if leg.get_title():
        leg.get_title().set_color(INK_2)
        leg.get_title().set_fontsize(8)


def fig_vm_load_hist(vm_load: pd.DataFrame, path: Path) -> None:
    fig, ax = _axes("VM mean CPU usage in the training period")
    v = np.clip(vm_load["vm_cpu_mean"].to_numpy(dtype=np.float64), 0.01, 100)
    ax.hist(v, bins=np.logspace(-2, 2, 41), color=SERIES_COLORS[0], edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    for x in (1, 5, 20):
        ax.axvline(x, color=INK_2, linestyle="--", linewidth=1)
    counts = vm_load["load_group"].value_counts()
    for g in LOAD_LABELS:
        ax.plot([], [], " ", label=f"{g}: {int(counts.get(g, 0))} VMs")
    _legend(ax, title="load group (cut at 1, 5, 20 %)", loc="upper right")
    _label(ax, "VM mean CPU usage, training period (%) [log; clipped to 0.01-100]", "VMs")
    _save(fig, path)


def fig_hourly_pattern(hourly: pd.DataFrame, path: Path) -> None:
    fig, ax = _axes("Hour-of-day pattern of the target (training period)")
    for (col, name), color in zip((("weekday_mean_y", "weekday"), ("weekend_mean_y", "weekend")),
                                  SERIES_COLORS, strict=False):
        ax.plot(hourly["hour"], hourly[col], color=color, linewidth=2, marker="o", markersize=4,
                label=name)
    ax.set_xticks(range(0, 24, 2))
    _legend(ax, loc="upper left")
    _label(ax, "hour of day (UTC)", "mean of next-30-min max CPU (%)")
    _save(fig, path)


def _grouped_bars(ax: plt.Axes, cats: Sequence[str], series: Sequence[tuple[str, np.ndarray]],
                  value_labels: bool = False) -> None:
    width = 0.8 / len(series)
    x = np.arange(len(cats))
    for i, ((name, vals), color) in enumerate(zip(series, SERIES_COLORS, strict=False)):
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * width, vals, width, color=color,
                      edgecolor="white", linewidth=1, label=name)
        if value_labels:
            ax.bar_label(bars, fmt="%.2f", fontsize=7, color=INK_2, padding=2)
    ax.set_xticks(x, cats)


def fig_mae_val_eval(val: pd.DataFrame, ev: pd.DataFrame, path: Path) -> None:
    fig, ax = _axes("MAE by model: validation vs evaluation (same rows within each period)")
    order = list(ORDER)
    _grouped_bars(ax, order, [
        ("validation", val.set_index("model").loc[order, "mae"].to_numpy()),
        ("evaluation", ev.set_index("model").loc[order, "mae"].to_numpy()),
    ], value_labels=True)
    _legend(ax, loc="upper right")
    _label(ax, "model", "MAE (CPU %p)")
    _save(fig, path)


def fig_improvement_by_group(vg: pd.DataFrame, eg: pd.DataFrame, path: Path) -> None:
    fig, ax = _axes("Improvement over B1 by load group")
    v, e = vg.set_index(["model", "load_group"]), eg.set_index(["model", "load_group"])
    series = []
    for model in ("LAD", "HGB"):
        for name, src in (("val", v), ("eval", e)):
            vals = [100 * src.at[(model, g), "improvement_vs_ref"] for g in LOAD_LABELS]
            series.append((f"{model} {name}", np.asarray(vals)))
    _grouped_bars(ax, list(LOAD_LABELS), series)
    ax.axhline(0, color=INK_2, linewidth=1)
    _legend(ax, loc="upper right", ncols=2)
    _label(ax, "load group (training-period VM mean CPU %)", "improvement vs B1 (%)")
    _save(fig, path)


def fig_feature_importance(importance: pd.DataFrame, path: Path) -> None:
    fig, ax = _axes("Grouped permutation importance (validation sample)")
    imp = importance.set_index(["group", "model"])
    groups = list(FEATURE_GROUPS)
    y = np.arange(len(groups))
    height = 0.38
    for i, (model, color) in enumerate(zip(("HGB", "LAD"), SERIES_COLORS, strict=False)):
        vals = [imp.at[(g, model), "delta_mae_mean"] for g in groups]
        ax.barh(y + (i - 0.5) * height, vals, height, color=color, edgecolor="white", linewidth=1,
                label=model)
    ax.set_yticks(y, groups)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axvline(0, color=INK_2, linewidth=1)
    _legend(ax, loc="lower right")
    _label(ax, "MAE increase when permuted (validation sample, CPU %p)", "feature group")
    _save(fig, path)


# ── CLI (SDD §5.3) ──────────────────────────────────────────────
def _write_json(path: Path, obj: dict) -> None:
    _atomic_write(path, lambda f: f.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    """CLI. 종료 코드: 0 성공, 1 입력 오류(파일 없음·체크섬 불일치), 2 잠금 파일 없음,
    3 eval_per_vm.csv와 eval.csv 불일치."""
    p = argparse.ArgumentParser(description="Phase 6a 보고서 재료 (SDD v1)")
    p.add_argument("--dataset", type=Path, default=DEFAULT_OUT)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--models", type=Path, default=DEFAULT_MODELS_OUT)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)
    rd = args.results_dir
    out = args.out_dir
    t0 = time.time()

    # 1. 잠금 파일 (없으면 다른 파일을 읽지 않는다)
    if not (rd / LOCK_NAME).exists():
        print(f"잠금 파일이 없다: {rd / LOCK_NAME}. 평가 결과가 확정되지 않았다", file=sys.stderr)
        return 2
    # 2. 결과 파일
    missing = [f for f in REQUIRED_RESULTS if not (rd / f).exists()]
    if missing:
        print(f"결과 파일 없음: {missing}", file=sys.stderr)
        return 1
    # 3. eval_per_vm.csv ↔ eval.csv
    per_vm = pd.read_csv(rd / "eval_per_vm.csv")
    ev = pd.read_csv(rd / "eval.csv").set_index("model")
    try:
        _, w, _ = per_vm_matrix(per_vm)
        wm = weighted_mae(per_vm)
    except ValueError as e:
        print(f"eval_per_vm.csv 형식 오류: {e}", file=sys.stderr)
        return 3
    diff = float(np.max(np.abs(wm.to_numpy() - ev.loc[list(ORDER), "mae"].to_numpy())))
    rows_ok = bool((ev.loc[list(ORDER), "n_rows"] == int(w.sum())).all())
    if not (diff <= CONSISTENCY_TOL and rows_ok):
        print(f"eval_per_vm.csv와 eval.csv 불일치: MAE 최대 차이 {diff}, 행 수 일치 {rows_ok}",
              file=sys.stderr)
        return 3
    # 4. 부트스트랩
    boot = bootstrap_ci(per_vm)
    # 5~7. 데이터셋, 학습 구간 탐색, 모델, 중요도
    try:
        df = pd.read_pickle(args.dataset)
        if content_sha256(df) != PHASE1_CONTENT_SHA256:
            print("Phase 1 데이터셋 해시 불일치", file=sys.stderr)
            return 1
        models = load_models(args.models, MODELS_FILE_SHA256)
    except (FileNotFoundError, ValueError) as e:
        print(f"입력 오류: {e}", file=sys.stderr)
        return 1
    vm_load = vm_load_table(df)
    hourly = hourly_pattern(df)
    val_rows = df[df["split"] == "val"].reset_index(drop=True)
    del df
    importance = permutation_importance_groups(val_rows, lambda d: predict(models, d))
    del val_rows
    # 8. 출력
    out.mkdir(parents=True, exist_ok=True)
    fig_vm_load_hist(vm_load, out / FIGURES[0])
    fig_hourly_pattern(hourly, out / FIGURES[1])
    fig_mae_val_eval(pd.read_csv(rd / "models_val.csv"), ev.reset_index(), out / FIGURES[2])
    fig_improvement_by_group(pd.read_csv(rd / "models_val_by_load_group.csv"),
                             pd.read_csv(rd / "eval_by_load_group.csv"), out / FIGURES[3])
    fig_feature_importance(importance, out / FIGURES[4])
    _atomic_write(out / "bootstrap_eval.csv", lambda f: boot.to_csv(f, index=False))
    _atomic_write(out / "feature_importance.csv", lambda f: importance.to_csv(f, index=False))
    tables = build_tables(rd, boot, importance)
    _atomic_write(out / "tables.md", lambda f: f.write_text(tables, encoding="utf-8"))
    files = [*FIGURES, "bootstrap_eval.csv", "feature_importance.csv", "tables.md", "report_summary.json"]
    _write_json(out / "report_summary.json", {
        "inputs": {
            "dataset_content_sha256": PHASE1_CONTENT_SHA256,
            "models_file_sha256": MODELS_FILE_SHA256,
            "eval_per_vm_sha256": file_sha256(rd / "eval_per_vm.csv"),
        },
        "params": {"boot_b": BOOT_B, "boot_seed": BOOT_SEED, "ci_level": CI_LEVEL,
                   "perm_sample": PERM_SAMPLE, "perm_repeats": PERM_REPEATS, "perm_seed": PERM_SEED},
        "checks": {"eval_weighted_mae_max_abs_diff": diff, "n_vms_bootstrap": int(boot["n_vms"].iloc[0]),
                   "n_perm_rows": int(importance["n_rows"].iloc[0])},
        "files": files,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
                     "sklearn": sklearn.__version__},
        "elapsed_sec": round(time.time() - t0, 1),
    })
    for r in boot.itertuples(index=False):
        print(f"{r.model:>5} mae {r.mae:.4f} impr {r.improvement_vs_ref:+.4f} "
              f"CI [{r.ci_low:+.4f}, {r.ci_high:+.4f}] win {r.vm_win_rate:.3f}")
    print(f"출력: {out} ({len(files)}개 파일), {time.time() - t0:.1f}초")
    return 0


if __name__ == "__main__":
    sys.exit(main())
