"""Phase 1 — 학습용 데이터셋 생성 (docs/SDD/sdd-phase1-dataset.v1.md).

정제본에서 학습·검증 행의 타깃 y(t) = max(x[t+1..t+6])와 피처 38개를 만든다.
평가 구간(ts >= CUT2)의 값은 읽은 직후 NaN으로 바꿔 어떤 계산에도 쓰지 않는다.

    python3 src/ml/dataset.py            # 생성
    python3 src/ml/dataset.py --verify   # V1–V5 검증
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# ── 상수 (SDD §5.1) ─────────────────────────────────────────────
CUT1: float = 1378129212.4          # 2013-09-02 13:40 UTC, 학습/검증 경계
CUT2: float = 1378518005.2          # 2013-09-07 01:40 UTC, 검증/평가 경계
STEP_SEC: int = 300
GAP_SEC: int = 600                  # 이 값을 넘는 간격은 공백
H: int = 6                          # 타깃 창 30분
DAY: int = 288
WEEK: int = 2016
MIN_ACTIVE_ROWS: int = 2000
MIN_TRAIN_ROWS: int = 2016
SHORT_INTERVAL_SEC: int = 290
MAX_SHORT_INTERVAL_SHARE: float = 0.01
COVERAGE: float = 0.90              # 36·288 슬롯 창의 최소 관측 비율
INPUT_SHA256: str = "ee2426537153c0dd024e8a828a94acf6984f9940353abdc253574b4a93e65072"
SEED: int = 42                      # --verify의 VM 표본 추출에만 사용

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "vm_all_1250_clean.csv"
DEFAULT_OUT = ROOT / "data" / "interim" / "ml_dataset_v1.pkl"
DEFAULT_RESULTS = ROOT / "results" / "ml_v1"

# ── 입력 컬럼 (SDD §5.2) ────────────────────────────────────────
RAW_COLUMNS: dict[str, str] = {
    "vm_id": "vm_id",
    "Timestamp [ms]": "ts",              # 실제 단위는 초
    "CPU cores": "cores",
    "CPU usage [%]": "cpu",
    "Memory usage [KB]": "mem",
    "Disk read throughput [KB/s]": "disk_r",
    "Disk write throughput [KB/s]": "disk_w",
    "Network received throughput [KB/s]": "net_rx",
    "Network transmitted throughput [KB/s]": "net_tx",
}
RAW_DTYPES: dict[str, str] = {
    "vm_id": "int64", "Timestamp [ms]": "int64", "CPU cores": "int64",
    "CPU usage [%]": "float64", "Memory usage [KB]": "float64",
    "Disk read throughput [KB/s]": "float64", "Disk write throughput [KB/s]": "float64",
    "Network received throughput [KB/s]": "float64", "Network transmitted throughput [KB/s]": "float64",
}
AUX: tuple[str, ...] = ("mem", "disk_r", "disk_w", "net_rx", "net_tx")
VALUE_COLUMNS: tuple[str, ...] = ("cpu",) + AUX

# ── 피처 이름 (SDD §5.5, 출력 순서) ──────────────────────────────
VM_STAT_FEATURES: list[str] = ["vm_cores", "vm_cpu_mean", "vm_cpu_std", "vm_cpu_p99"]
FEATURES: list[str] = (
    [f"cpu_lag_{j}" for j in range(12)]
    + ["cpu_max_6", "cpu_max_36", "cpu_max_288", "cpu_mean_36", "cpu_mean_288"]
    + ["y_lag_288", "y_lag_576", "y_lag_2016", "y_med7"]
    + [f"{m}_{kind}" for m in AUX for kind in ("log_0", "log_mean_6")]
    + ["hour_sin", "hour_cos", "dow"]
    + VM_STAT_FEATURES
)
CAUSAL_FEATURES: list[str] = [f for f in FEATURES if f not in VM_STAT_FEATURES]
EXCLUSION_REASONS: tuple[str, ...] = ("active_rows_lt_2000", "irregular_interval", "train_rows_lt_2016")

assert len(FEATURES) == 38 and len(CAUSAL_FEATURES) == 34


# ── 격자·창 연산 ────────────────────────────────────────────────
def assign_slots(ts: np.ndarray) -> np.ndarray:
    """ts: int64, 정렬·중복 없음, 길이 >= 1. 반환: int64 슬롯 번호(SDD §5.4)."""
    ts = np.asarray(ts, dtype=np.int64)
    dt = np.diff(ts)
    step = np.where(dt <= GAP_SEC, 1, np.rint(dt / STEP_SEC)).astype(np.int64)
    return np.concatenate([[0], np.cumsum(step)]).astype(np.int64)


def to_grid(slots: np.ndarray, values: np.ndarray) -> np.ndarray:
    """길이 slots[-1] + 1인 float64 배열. 측정 없는 슬롯은 NaN."""
    grid = np.full(int(slots[-1]) + 1, np.nan)
    grid[slots] = np.asarray(values, dtype=np.float64)
    return grid


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """out[t] = a[t − k]. 범위 밖은 NaN."""
    out = np.full(len(a), np.nan)
    if k < len(a):
        out[k:] = a[: len(a) - k]
    return out


def _window_strict(a: np.ndarray, w: int, fn) -> np.ndarray:
    """a[t−w+1..t]에 fn 적용. 창에 NaN이 있거나 범위를 벗어나면 NaN."""
    padded = np.concatenate([np.full(w - 1, np.nan), a])
    return fn(sliding_window_view(padded, w), axis=1)


def _window_coverage(a: np.ndarray, w: int, min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """a[t−w+1..t]의 관측값만으로 (max, mean). 관측 칸 < min_obs면 NaN."""
    obs = ~np.isnan(a)
    cs_n = np.concatenate([[0], np.cumsum(obs)])
    cs_s = np.concatenate([[0.0], np.cumsum(np.where(obs, a, 0.0))])
    idx = np.arange(len(a))
    lo = np.maximum(idx - w + 1, 0)
    n = cs_n[idx + 1] - cs_n[lo]
    total = cs_s[idx + 1] - cs_s[lo]
    padded = np.concatenate([np.full(w - 1, -np.inf), np.where(obs, a, -np.inf)])
    mx = sliding_window_view(padded, w).max(axis=1)
    ok = n >= min_obs
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / n
    return np.where(ok, mx, np.nan), np.where(ok, mean, np.nan)


def target_max(x: np.ndarray, h: int = H) -> np.ndarray:
    """x와 같은 길이. out[t] = max(x[t+1..t+h]), 창에 NaN이 있거나 범위를 벗어나면 NaN."""
    padded = np.concatenate([np.asarray(x, dtype=np.float64)[1:], np.full(h, np.nan)])
    return sliding_window_view(padded, h).max(axis=1)


def _vm_stats(ts: np.ndarray, cores: np.ndarray, cpu: np.ndarray) -> dict[str, float]:
    """ts < CUT1 측정만으로 VM 통계 4개 (SDD §5.5)."""
    m = ts < CUT1
    if not m.any():
        return {k: np.nan for k in VM_STAT_FEATURES}
    c = cpu[m]
    return {
        "vm_cores": float(np.median(cores[m])),
        "vm_cpu_mean": float(np.mean(c)),
        "vm_cpu_std": float(np.std(c)),
        "vm_cpu_p99": float(np.quantile(c, 0.99)),
    }


def vm_rows(ts: np.ndarray, cores: np.ndarray, values: dict[str, np.ndarray]) -> pd.DataFrame:
    """VM 하나(전처리 완료). values 키: cpu, mem, disk_r, disk_w, net_rx, net_tx.
    반환: 측정이 있는 슬롯마다 한 행. 컬럼 = slot, ts, ts_end, y, 피처 38개(NaN 허용, split 미적용)."""
    ts = np.asarray(ts, dtype=np.int64)
    slots = assign_slots(ts)
    x = to_grid(slots, values["cpu"])
    tsg = to_grid(slots, ts)
    y = target_max(x)
    n_min36, n_min288 = int(np.ceil(COVERAGE * 36)), int(np.ceil(COVERAGE * DAY))

    cols: dict[str, np.ndarray] = {}
    for j in range(12):
        cols[f"cpu_lag_{j}"] = _shift(x, j)
    cols["cpu_max_6"] = _window_strict(x, 6, np.max)
    max36, mean36 = _window_coverage(x, 36, n_min36)
    max288, mean288 = _window_coverage(x, DAY, n_min288)
    cols["cpu_max_36"], cols["cpu_max_288"] = max36, max288
    cols["cpu_mean_36"], cols["cpu_mean_288"] = mean36, mean288

    lags = np.stack([_shift(y, DAY * k) for k in range(1, 8)], axis=1)
    cols["y_lag_288"], cols["y_lag_576"], cols["y_lag_2016"] = lags[:, 0], lags[:, 1], lags[:, 6]
    med = np.full(len(y), np.nan)
    full = ~np.isnan(lags).any(axis=1)
    if full.any():
        med[full] = np.median(lags[full], axis=1)
    cols["y_med7"] = med

    for m in AUX:
        v = to_grid(slots, values[m])
        cols[f"{m}_log_0"] = np.log1p(v)
        cols[f"{m}_log_mean_6"] = np.log1p(_window_strict(v, 6, np.mean))

    out = pd.DataFrame({k: arr[slots] for k, arr in cols.items()})
    phase = 2 * np.pi * (ts % 86400) / 86400
    out["hour_sin"] = np.sin(phase)
    out["hour_cos"] = np.cos(phase)
    out["dow"] = pd.to_datetime(ts, unit="s").dayofweek.to_numpy().astype(np.float64)
    stats = _vm_stats(ts, np.asarray(cores), np.asarray(values["cpu"], dtype=np.float64))
    for k in VM_STAT_FEATURES:
        out[k] = stats[k]

    end_slot = slots + H
    ts_end = np.full(len(slots), np.nan)
    inside = end_slot < len(tsg)
    ts_end[inside] = tsg[end_slot[inside]]
    out.insert(0, "slot", slots)
    out.insert(1, "ts", ts)
    out.insert(2, "ts_end", ts_end)
    out.insert(3, "y", y[slots])
    return out[["slot", "ts", "ts_end", "y"] + FEATURES]


def assign_split(ts_t: np.ndarray, ts_end: np.ndarray) -> np.ndarray:
    """object 배열: "train" / "val" / "" (SDD §5.6). ts_end가 NaN이면 ""."""
    ts_t = np.asarray(ts_t, dtype=np.float64)
    ts_end = np.asarray(ts_end, dtype=np.float64)
    out = np.full(len(ts_t), "", dtype=object)
    has_end = ~np.isnan(ts_end)
    out[has_end & (ts_end < CUT1)] = "train"
    out[has_end & (ts_t >= CUT1) & (ts_end < CUT2)] = "val"
    return out


# ── 전처리 (SDD §5.3) ───────────────────────────────────────────
def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """raw: §5.2 내부 이름 컬럼. 반환: (남은 행, excluded_vms[vm_id, reason], 단계별 행 수)."""
    counts = {"raw": len(raw)}
    vm = raw["vm_id"].to_numpy()
    ts = raw["ts"].to_numpy()
    same_vm = vm[1:] == vm[:-1]
    if (np.diff(vm) < 0).any() or (np.diff(ts)[same_vm] < 0).any():
        raise ValueError("입력이 (vm_id, ts) 순으로 정렬되어 있지 않다")

    dup = np.concatenate([[False], same_vm & (ts[1:] == ts[:-1])])
    df = raw.loc[~dup]
    counts["after_dedupe"] = len(df)
    df = df.loc[df["cores"].to_numpy() != 0].reset_index(drop=True)
    counts["after_cores"] = len(df)

    df = df.copy()
    df.loc[df["ts"].to_numpy() >= CUT2, list(VALUE_COLUMNS)] = np.nan

    vm = df["vm_id"].to_numpy()
    ts = df["ts"].to_numpy()
    same_vm = np.concatenate([[False], vm[1:] == vm[:-1]])
    dt = np.concatenate([[0], np.diff(ts)])
    per_vm = pd.DataFrame({
        "vm_id": vm,
        "interval": same_vm,
        "short": same_vm & (dt < SHORT_INTERVAL_SEC),
        "train": ts < CUT1,
    }).groupby("vm_id", sort=True).agg(
        n=("interval", "size"), n_int=("interval", "sum"), n_short=("short", "sum"), n_train=("train", "sum"))

    reason = pd.Series("", index=per_vm.index, dtype=object)
    share = per_vm["n_short"] / per_vm["n_int"].where(per_vm["n_int"] > 0)
    for name, cond in (
        ("train_rows_lt_2016", per_vm["n_train"] < MIN_TRAIN_ROWS),
        ("irregular_interval", share.fillna(0) > MAX_SHORT_INTERVAL_SHARE),
        ("active_rows_lt_2000", per_vm["n"] < MIN_ACTIVE_ROWS),
    ):  # 뒤에 쓴 사유가 앞의 것을 덮으므로, 결과는 SDD의 순서대로 처음 해당하는 사유
        reason[cond] = name
    excluded = reason[reason != ""].rename("reason").rename_axis("vm_id").reset_index()
    excluded["vm_id"] = excluded["vm_id"].astype(np.int64)

    df = df.loc[~df["vm_id"].isin(excluded["vm_id"])].reset_index(drop=True)
    counts["after_vm_exclusion"] = len(df)
    return df, excluded, counts


# ── 데이터셋 생성 ───────────────────────────────────────────────
def content_sha256(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()


def _quantiles(a: np.ndarray) -> dict[str, float | None]:
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return {q: None for q in ("0.5", "0.9", "0.99", "1.0")}
    return {str(q): float(np.quantile(a, q)) for q in (0.5, 0.9, 0.99, 1.0)}


def _vm_bounds(vm: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(np.concatenate([[True], vm[1:] != vm[:-1]]))
    ends = np.concatenate([starts[1:], [len(vm)]])
    return list(zip(starts.tolist(), ends.tolist()))


def build_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """preprocess → VM별 vm_rows → split·NaN 필터 → §5.7 테이블. dict는 §5.8 중 입력·환경·시간을 뺀 키
    (+ main이 CSV로 쓰고 지우는 excluded_vms_table)."""
    df, excluded, counts = preprocess(raw)
    vm_all = df["vm_id"].to_numpy()
    ts_all = df["ts"].to_numpy()
    cores_all = df["cores"].to_numpy()
    vals_all = {c: df[c].to_numpy() for c in VALUE_COLUMNS}

    parts: list[pd.DataFrame] = []
    off288: list[np.ndarray] = []
    off2016: list[np.ndarray] = []
    n_empty = 0
    for s, e in _vm_bounds(vm_all):
        ts = ts_all[s:e]
        rows = vm_rows(ts, cores_all[s:e], {c: v[s:e] for c, v in vals_all.items()})
        slots = rows["slot"].to_numpy()
        n_empty += int(slots[-1] + 1 - len(slots))
        split = assign_split(rows["ts"].to_numpy(), rows["ts_end"].to_numpy())
        keep = (split != "") & rows[["y"] + FEATURES].notna().all(axis=1).to_numpy()
        if not keep.any():
            continue
        rows = rows.loc[keep]
        rows.insert(0, "vm_id", vm_all[s])
        rows.insert(4, "split", split[keep])
        parts.append(rows)
        tsg = to_grid(slots, ts)
        kept_slots, kept_ts = rows["slot"].to_numpy(), rows["ts"].to_numpy()
        for lag, period, sink in ((DAY, 86400, off288), (WEEK, 604800, off2016)):
            ref = kept_slots - lag
            ok = ref >= 0
            sink.append(kept_ts[ok] - tsg[ref[ok]] - period)

    out = pd.concat(parts, ignore_index=True)
    out = out.astype({"vm_id": np.int32, "slot": np.int32, "ts": np.int64, "ts_end": np.int64, "y": np.float64})
    out[FEATURES] = out[FEATURES].astype(np.float32)
    out["split"] = pd.Categorical(out["split"], categories=["train", "val"])
    out = out.sort_values(["vm_id", "slot"], kind="stable").reset_index(drop=True)
    out = out[["vm_id", "slot", "ts", "ts_end", "split", "y"] + FEATURES]

    stats = {
        "cut1": CUT1,
        "cut2": CUT2,
        "n_rows": counts,
        "excluded_vms": {r: int((excluded["reason"] == r).sum()) for r in EXCLUSION_REASONS},
        "n_vms": {
            "used": len(np.unique(vm_all)),
            "train": int(out.loc[out["split"] == "train", "vm_id"].nunique()),
            "val": int(out.loc[out["split"] == "val", "vm_id"].nunique()),
        },
        "n_empty_slots": n_empty,
        "rows": {"train": int((out["split"] == "train").sum()), "val": int((out["split"] == "val").sum())},
        "seasonal_offset_sec": {
            "lag_288": _quantiles(np.concatenate(off288) if off288 else np.array([])),
            "lag_2016": _quantiles(np.concatenate(off2016) if off2016 else np.array([])),
        },
        "feature_columns": FEATURES,
        "content_sha256": content_sha256(out),
        "excluded_vms_table": excluded.sort_values("vm_id").to_dict("records"),
    }
    return out, stats


# ── 입출력 ──────────────────────────────────────────────────────
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_raw(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, usecols=list(RAW_COLUMNS), dtype=RAW_DTYPES)
    return raw.rename(columns=RAW_COLUMNS)[list(RAW_COLUMNS.values())]


def _atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _build(args) -> int:
    t0 = time.time()
    digest = file_sha256(args.input)
    if digest != INPUT_SHA256:
        print(f"입력 체크섬 불일치: {digest} != {INPUT_SHA256}", file=sys.stderr)
        return 1
    out, stats = build_dataset(read_raw(args.input))
    excluded = pd.DataFrame(stats.pop("excluded_vms_table"), columns=["vm_id", "reason"])

    summary = {"input_path": str(args.input.relative_to(ROOT) if args.input.is_relative_to(ROOT) else args.input),
               "input_sha256": digest, **stats,
               "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
               "elapsed_sec": round(time.time() - t0, 1)}
    _atomic_write(args.out, lambda p: out.to_pickle(p))
    _atomic_write(args.results_dir / "excluded_vms.csv", lambda p: excluded.to_csv(p, index=False))
    _atomic_write(args.results_dir / "dataset_summary.json",
                  lambda p: p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"))
    print(json.dumps({k: summary[k] for k in ("rows", "n_vms", "excluded_vms", "elapsed_sec")}, ensure_ascii=False))
    return 0


def _verify(args) -> int:
    summary = json.loads((args.results_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    df = pd.read_pickle(args.out)
    checks: dict[str, bool] = {}

    checks["V1"] = (summary["input_sha256"] == INPUT_SHA256 and summary["cut1"] == CUT1
                    and summary["cut2"] == CUT2)
    checks["V2"] = (not df[["y"] + FEATURES].isna().any().any()
                    and set(df["split"].astype(str).unique()) <= {"train", "val"})
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    checks["V3"] = (bool(tr["ts_end"].max() < CUT1) and bool(va["ts"].min() >= CUT1)
                    and bool(va["ts_end"].max() < CUT2) and not (df["ts"] >= CUT2).any())
    checks["V4"] = content_sha256(df) == summary["content_sha256"]

    pre, _, _ = preprocess(read_raw(args.input))
    rng = np.random.default_rng(SEED)
    vms = rng.choice(np.sort(df["vm_id"].unique()), size=min(args.n_vms, df["vm_id"].nunique()), replace=False)
    bad = 0
    for vm in np.sort(vms):
        g = pre[pre["vm_id"] == vm]
        ts = g["ts"].to_numpy()
        mine = df[df["vm_id"] == vm]
        picks = rng.choice(len(mine), size=min(50, len(mine)), replace=False)
        for i in np.sort(picks):
            row = mine.iloc[i]
            vals = {c: g[c].to_numpy().copy() for c in VALUE_COLUMNS}
            later = ts > row["ts"]
            for c in VALUE_COLUMNS:
                vals[c][later] += 1000.0
            again = vm_rows(ts, g["cores"].to_numpy(), vals)
            rec = again.loc[again["slot"] == row["slot"], CAUSAL_FEATURES].to_numpy(dtype=np.float32)[0]
            if not np.array_equal(rec, row[CAUSAL_FEATURES].to_numpy(dtype=np.float32)):
                bad += 1
    checks["V5"] = bad == 0
    print(json.dumps({**checks, "V5_mismatch_rows": bad, "V5_vms": len(vms)}, ensure_ascii=False))
    return 0 if all(checks.values()) else 1


def main(argv: list[str] | None = None) -> int:
    """CLI. 성공 0, 검증 실패 1."""
    p = argparse.ArgumentParser(description="Phase 1 학습용 데이터셋 생성 (SDD v1)")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--verify", action="store_true", help="출력 파일을 V1–V5로 검증")
    p.add_argument("--n-vms", type=int, default=20)
    args = p.parse_args(argv)
    args.input = args.input.resolve()
    return _verify(args) if args.verify else _build(args)


if __name__ == "__main__":
    sys.exit(main())
