"""GWA-T-12 ML 적합성 검증: 검증 구간까지 실행한다 (data/GWA_T12_ML적합성_검증계획.md v1.0).

실행: ml_confo_verifi 폴더에서 `.venv/bin/python -m src.validate_gwa_t12`

평가 구간 보호
- 평가 구간(ts >= cut2)의 CPU·디스크 값은 CSV 배치를 파싱한 직후 버린다. 저장·집계·학습·평가에 쓰지 않는다.
- 평가 구간에서는 시각과 코어 수만 사용해 VM 제외 여부와 평가 행 수를 계산한다.
- 이 스크립트에는 평가 구간을 계산하는 경로가 없다. 따라서 최종 판정은 내리지 않고,
  G1~G3 중 검증 구간으로 볼 수 있는 항목만 '사전 점검'으로 기록한다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn
from numpy.lib.stride_tricks import sliding_window_view
from pyarrow import csv as pacsv
from scipy.linalg import solve
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .config import DAY, H, ROOT, SEED, STEP_SEC

CLEAN_CSV = ROOT / "data" / "vm_all_1250_clean.csv"
CLEAN_SHA = "ee2426537153c0dd024e8a828a94acf6984f9940353abdc253574b4a93e65072"
PLAN = ROOT / "data" / "GWA_T12_ML적합성_검증계획.md"
RECORD = ROOT / "data" / "GWA_T12_ML적합성_검증_실행기록.md"
OUT_DATA = ROOT / "data" / "interim" / "validation"
OUT = ROOT / "results" / "gwa_t12_validation"

C_VM, C_TS, C_CORES, C_CPU, C_DISK = (
    "vm_id", "Timestamp [ms]", "CPU cores", "CPU usage [%]", "Disk read throughput [KB/s]")
EXPECTED = {"rows": 11_221_800, "dup_rows": 452_577, "dup_vms": 122, "zero_rows": 1_593_544,
            "vms": 1250, "vms_active": 1177}

MIN_ACTIVE_ROWS = 2000
MIN_TRAIN_SLOTS = 2016
WINDOW_SEC = H * STEP_SEC
ALPHAS = (0.1, 1.0, 10.0, 100.0)
N_BOOT = 1000
SPIKE = 10.0
RULES = ("B0", "B1", "B2", "B3")
GROUPS = ("<1%", "1-5%", "5-20%", ">20%")

DYNAMIC = ([f"x_lag{k}" for k in range(12)]
           + ["max_6", "max_36", "max_288", "mean_36", "mean_288"]
           + ["y_lag288", "y_lag576", "y_lag2016", "y_med7"]
           + ["disk_now", "disk_mean6", "tod_sin", "tod_cos"]
           + [f"dow_{k}" for k in range(7)])
STATIC = ["cores", "vm_mean", "vm_std", "vm_p99"]
FEATURES = DYNAMIC + STATIC
IDX = {n: i for i, n in enumerate(FEATURES)}
DISK_IDX = [IDX["disk_now"], IDX["disk_mean6"]]


class Record:
    """실행 과정을 마크다운 파일에 바로바로 남긴다."""

    def __init__(self, path: Path):
        self.path = path
        self.t0 = time.time()
        if not path.exists():
            path.write_text("# GWA-T-12 ML 적합성 검증 실행 기록\n", encoding="utf-8")

    def write(self, text: str) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    def run_header(self) -> None:
        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.write(f"\n## 실행 로그 ({now} 시작)\n")

    def stage(self, title: str) -> None:
        print(f"\n=== {title}", flush=True)
        self.write(f"\n### {title}\n")

    def log(self, msg: str) -> None:
        el = time.time() - self.t0
        print(f"[{el:7.1f}s] {msg}", flush=True)
        self.write(f"- `{el:7.1f}s` {msg}")

    def table(self, df: pd.DataFrame, digits: int = 4) -> None:
        def cell(v):
            if isinstance(v, (float, np.floating)):
                return "—" if np.isnan(v) else f"{v:.{digits}f}"
            if isinstance(v, (int, np.integer)):
                return f"{int(v):,}"
            return str(v)
        lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
        lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
        self.write("\n" + "\n".join(lines) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def rolling(a: np.ndarray, w: int, fn) -> np.ndarray:
    """a[i-w+1..i]의 통계. 창 안에 NaN이 있으면 NaN."""
    o = np.full(len(a), np.nan)
    if len(a) >= w:
        o[w - 1:] = fn(sliding_window_view(a, w), axis=1)
    return o


def lag(a: np.ndarray, k: int) -> np.ndarray:
    o = np.full(len(a), np.nan)
    if 0 < k < len(a):
        o[k:] = a[:-k]
    elif k == 0:
        o = a.copy()
    return o


def target(x: np.ndarray) -> np.ndarray:
    """y(t) = max(x[t+1..t+6])"""
    y = np.full(len(x), np.nan)
    if len(x) > H:
        y[:-H] = rolling(x, H, np.max)[H:]
    return y


def dynamic_features(x: np.ndarray, disk: np.ndarray, real_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """시점 t 이하의 값만 쓰는 피처 행렬과 타깃을 만든다."""
    N = len(x)
    y = target(x)
    seasonal = np.vstack([lag(y, DAY * k) for k in range(1, 8)])
    med7 = np.median(seasonal, axis=0)  # NaN이 하나라도 있으면 NaN
    ts = np.where(real_ts >= 0, real_ts.astype(float), np.nan)
    phase = 2 * np.pi * (np.mod(ts, 86400) / 86400)
    dow = np.mod(np.floor(ts / 86400) + 3, 7)  # 1970-01-01 = 목요일, 월요일 = 0
    cols = [lag(x, k) for k in range(12)]
    cols += [rolling(x, 6, np.max), rolling(x, 36, np.max), rolling(x, DAY, np.max),
             rolling(x, 36, np.mean), rolling(x, DAY, np.mean)]
    cols += [seasonal[0], seasonal[1], seasonal[6], med7]
    cols += [disk.copy(), rolling(disk, 6, np.mean), np.sin(phase), np.cos(phase)]
    cols += [np.where(np.isnan(dow), np.nan, (dow == k).astype(float)) for k in range(7)]
    F = np.empty((N, len(DYNAMIC)))
    for j, c in enumerate(cols):
        F[:, j] = c
    return F, y


def vm_statistics(x: np.ndarray, real_ts: np.ndarray, cores: np.ndarray, cut1: float) -> np.ndarray:
    """VM 특성. 학습 구간(ts < cut1) 값만 사용한다."""
    m = (real_ts >= 0) & (real_ts < cut1) & ~np.isnan(x)
    v = x[m]
    return np.array([np.median(cores[m]), v.mean(), v.std(), np.percentile(v, 99)])


def full_window(p: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(p)])
    o = np.zeros(len(p), bool)
    if len(p) >= w:
        o[w - 1:] = (c[w:] - c[:-w]) == w
    return o


def strict_mask(p: np.ndarray) -> np.ndarray:
    """측정 유무만으로, 피처·타깃 창에 빈 슬롯이 없는 행을 찾는다. CPU 값은 쓰지 않는다."""
    N = len(p)
    fut = np.zeros(N, bool)
    if N > H:
        fut[:-H] = full_window(p, H)[H:]
    ok = p & full_window(p, 12) & full_window(p, DAY) & fut
    for k in range(1, 8):
        s = np.zeros(N, bool)
        if N > DAY * k:
            s[DAY * k:] = fut[:-DAY * k]
        ok &= s
    return ok


def split_masks(real_ts: np.ndarray, cut1: float, cut2: float):
    obs = real_ts >= 0
    end = np.full(len(real_ts), -1, np.int64)
    if len(real_ts) > H:
        end[:-H] = real_ts[H:]
    tr = obs & (real_ts + WINDOW_SEC < cut1) & (end < cut1)
    va = obs & (real_ts >= cut1) & (real_ts + WINDOW_SEC < cut2) & (end < cut2)
    ev = obs & (real_ts >= cut2)
    return tr, va, ev, end


def grid(ts: np.ndarray, ts0: int) -> tuple[np.ndarray, np.ndarray]:
    """slot = round((ts - ts0) / 300). 같은 슬롯에 두 행이 오면 첫 행만 남긴다."""
    sl = np.rint((ts - ts0) / STEP_SEC).astype(np.int64)
    keep = np.r_[True, sl[1:] != sl[:-1]] if len(sl) else np.zeros(0, bool)
    return sl, keep


def group_bounds(v: np.ndarray):
    cuts = np.flatnonzero(v[1:] != v[:-1]) + 1
    return np.r_[0, cuts], np.r_[cuts, len(v)]


def ridge_design(X: np.ndarray) -> np.ndarray:
    Z = X.copy()
    Z[:, DISK_IDX] = np.log1p(Z[:, DISK_IDX])
    return Z


def ridge_solve(ZtZ: np.ndarray, Zty: np.ndarray, alpha: float) -> np.ndarray:
    return solve(ZtZ + alpha * np.eye(len(ZtZ)), Zty, assume_a="pos")


def self_test() -> list[str]:
    """합성 데이터로 타깃·피처·분할·Ridge 구현을 확인한다."""
    rng = np.random.default_rng(SEED)
    N = 3200
    x = rng.uniform(0, 100, N)
    disk = rng.uniform(0, 50, N)
    ts = 1_376_000_000 + STEP_SEC * np.arange(N)
    F, y = dynamic_features(x, disk, ts)
    for t in rng.integers(2100, N - 10, 50):
        assert y[t] == x[t + 1:t + 7].max()
        assert F[t, IDX["x_lag0"]] == x[t] and F[t, IDX["x_lag11"]] == x[t - 11]
        assert F[t, IDX["max_6"]] == x[t - 5:t + 1].max()
        assert F[t, IDX["max_288"]] == x[t - 287:t + 1].max()
        assert np.isclose(F[t, IDX["mean_288"]], x[t - 287:t + 1].mean())
        assert F[t, IDX["y_lag288"]] == x[t - 287:t - 281].max()
        assert F[t, IDX["y_lag2016"]] == x[t - 2015:t - 2009].max()
        med = np.median([x[t - 288 * k + 1:t - 288 * k + 7].max() for k in range(1, 8)])
        assert np.isclose(F[t, IDX["y_med7"]], med)
        assert np.isclose(F[t, IDX["disk_mean6"]], disk[t - 5:t + 1].mean())
    notes = ["타깃·시차·이동 통계·계절 피처가 정의식과 일치"]

    for t in rng.integers(2100, N - 10, 50):
        x2, d2 = x.copy(), disk.copy()
        x2[t + 1:] += rng.uniform(1, 50, N - t - 1)
        d2[t + 1:] += rng.uniform(1, 50, N - t - 1)
        F2, _ = dynamic_features(x2, d2, ts)
        assert np.array_equal(F[t], F2[t], equal_nan=True)
    notes.append("t 이후 값을 바꿔도 시점 t의 동적 피처 불변")

    gap = x.copy()
    gap[2500] = np.nan
    Fg, yg = dynamic_features(gap, disk, ts)
    p = ~np.isnan(gap)
    valid = ~np.isnan(Fg).any(1) & ~np.isnan(yg)
    assert np.array_equal(valid, strict_mask(p))
    notes.append("값 기반 NaN 제외와 측정 유무 기반 마스크가 일치")

    cut1, cut2 = float(ts[2000]) + 0.5, float(ts[2600]) + 0.5
    tr, va, ev, end = split_masks(ts, cut1, cut2)
    assert (end[tr] < cut1).all() and (end[va] < cut2).all() and not (tr & va).any() and not (va & ev).any()
    notes.append("분할 경계에서 타깃 창이 다음 구간으로 넘어가지 않음")

    A = rng.normal(size=(500, 6))
    b = A @ rng.normal(size=6) + rng.normal(size=500)
    Ac = A - A.mean(0)
    coef = ridge_solve(Ac.T @ Ac, Ac.T @ (b - b.mean()), 10.0)
    assert np.allclose(coef, Ridge(alpha=10.0, solver="cholesky").fit(A, b).coef_, atol=1e-8)
    notes.append("Ridge 정규방정식 풀이가 scikit-learn 결과와 일치")
    return notes


def read_index(rec: Record):
    tbl = pacsv.read_csv(CLEAN_CSV, convert_options=pacsv.ConvertOptions(
        include_columns=[C_VM, C_TS, C_CORES],
        column_types={C_VM: pa.int32(), C_TS: pa.int64(), C_CORES: pa.int32()}))
    vm, ts, cores = (tbl[c].to_numpy() for c in (C_VM, C_TS, C_CORES))
    del tbl
    assert len(vm) == EXPECTED["rows"]
    assert ((np.diff(vm) > 0) | ((np.diff(vm) == 0) & (np.diff(ts) >= 0))).all(), "CSV가 (vm, ts) 순서가 아님"
    dup = np.r_[False, (vm[1:] == vm[:-1]) & (ts[1:] == ts[:-1])]
    assert int(dup.sum()) == EXPECTED["dup_rows"] and len(np.unique(vm[dup])) == EXPECTED["dup_vms"]
    assert int((cores == 0).sum()) == EXPECTED["zero_rows"]
    active = ~dup & (cores > 0)
    rec.log(f"전체 {len(vm):,}행, 중복 시각 {int(dup.sum()):,}행(VM {EXPECTED['dup_vms']}개), "
            f"할당 0 {int((cores == 0).sum()):,}행(중복 제거 후 {int((cores[~dup] == 0).sum()):,}행), "
            f"활성 {int(active.sum()):,}행")
    v, t = vm[active], ts[active]
    ids, counts = np.unique(v, return_counts=True)
    kept = ids[counts >= MIN_ACTIVE_ROWS]
    assert len(kept) == EXPECTED["vms_active"]
    rec.log(f"활성 행 {MIN_ACTIVE_ROWS:,}개 미만 VM {EXPECTED['vms'] - len(kept)}개 제외, {len(kept):,}개 남음")
    m = np.isin(v, kept)
    return v[m], t[m], kept


def read_pre_cut2(cut2: float, kept: np.ndarray) -> pd.DataFrame:
    """ts < cut2 행만 남기며 CSV를 스트리밍한다. 평가 구간 값은 배치 파싱 직후 버려 어떤 계산에도 쓰지 않는다."""
    reader = pacsv.open_csv(
        CLEAN_CSV, read_options=pacsv.ReadOptions(block_size=1 << 26),
        convert_options=pacsv.ConvertOptions(
            include_columns=[C_VM, C_TS, C_CORES, C_CPU, C_DISK],
            column_types={C_VM: pa.int32(), C_TS: pa.int64(), C_CORES: pa.int32(),
                          C_CPU: pa.float64(), C_DISK: pa.float64()}))
    parts = {k: [] for k in ("vm", "ts", "cores", "cpu", "disk")}
    for batch in reader:
        ts = batch.column(C_TS).to_numpy()
        m = ts < cut2
        parts["vm"].append(batch.column(C_VM).to_numpy()[m])
        parts["ts"].append(ts[m])
        parts["cores"].append(batch.column(C_CORES).to_numpy()[m])
        parts["cpu"].append(batch.column(C_CPU).to_numpy()[m])
        parts["disk"].append(batch.column(C_DISK).to_numpy()[m])
    d = {k: np.concatenate(v) for k, v in parts.items()}
    dup = np.r_[False, (d["vm"][1:] == d["vm"][:-1]) & (d["ts"][1:] == d["ts"][:-1])]
    m = ~dup & (d["cores"] > 0) & np.isin(d["vm"], kept)
    return pd.DataFrame({k: v[m] for k, v in d.items()})


def per_vm_mae(err: np.ndarray, vi: np.ndarray, nvm: int) -> np.ndarray:
    with np.errstate(invalid="ignore"):  # 부하 그룹 집계에서 행이 없는 VM은 NaN으로 두고 호출부에서 제외
        return np.bincount(vi, weights=err, minlength=nvm) / np.bincount(vi, minlength=nvm)


def score(y, preds, vi, nvm, idx=None) -> pd.DataFrame:
    if idx is not None:
        y, vi = y[idx], vi[idx]
        preds = {k: v[idx] for k, v in preds.items()}
    present = np.bincount(vi, minlength=nvm) > 0
    vm_mae = {k: per_vm_mae(np.abs(p - y), vi, nvm)[present] for k, p in preds.items()}
    mae = {k: float(np.abs(p - y).mean()) for k, p in preds.items()}
    spike = y > SPIKE
    rows = []
    for k, p in preds.items():
        rows.append({
            "모델": k, "MAE": mae[k], "개선율_vs_B0": 1 - mae[k] / mae["B0"],
            "개선율_vs_B1": 1 - mae[k] / mae["B1"], "개선율_vs_Bstar": 1 - mae[k] / mae["B*"],
            "VM별MAE_중앙값": float(np.median(vm_mae[k])),
            "승률_vs_B1": float((vm_mae[k] < vm_mae["B1"]).mean()),
            "승률_vs_Bstar": float((vm_mae[k] < vm_mae["B*"]).mean()),
            "과소예측비율": float((p < y).mean()),
            "급증구간MAE": float(np.abs(p - y)[spike].mean()) if spike.any() else np.nan,
            "RMSE": float(np.sqrt(((p - y) ** 2).mean())),
        })
    return pd.DataFrame(rows)


def bootstrap(a, b, y, vi, nvm, rng) -> dict:
    sa = np.bincount(vi, weights=np.abs(a - y), minlength=nvm)
    sb = np.bincount(vi, weights=np.abs(b - y), minlength=nvm)
    n = np.bincount(vi, minlength=nvm).astype(float)
    W = rng.multinomial(nvm, np.full(nvm, 1 / nvm), size=N_BOOT).astype(float)
    diff = (W @ (sa - sb)) / (W @ n)
    return {"diff": float((sa.sum() - sb.sum()) / n.sum()),
            "ci_low": float(np.percentile(diff, 2.5)), "ci_high": float(np.percentile(diff, 97.5))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-hgb", action="store_true", help="HistGradientBoosting 참고 모델을 건너뛴다")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    rec = Record(RECORD)
    rec.run_header()
    rng = np.random.default_rng(SEED)

    rec.stage("0. 입력·환경 확인")
    csv_sha = sha256(CLEAN_CSV)
    assert csv_sha == CLEAN_SHA, "정제 CSV 체크섬이 동결기록과 다름"
    plan_text = PLAN.read_text(encoding="utf-8")
    sec7 = re.search(r"^## 7\..*?(?=^## 8\.)", plan_text, flags=re.S | re.M).group(0)
    plan_sha, sec7_sha = sha256(PLAN), hashlib.sha256(sec7.encode("utf-8")).hexdigest()
    rec.log(f"정제 CSV SHA-256 일치: `{csv_sha[:12]}…`")
    rec.log(f"계획서 SHA-256 `{plan_sha[:12]}…`, §7 본문 SHA-256 `{sec7_sha[:12]}…` (실행 시점 값이며 팀 동결 확인은 아님)")
    env = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "scipy": scipy.__version__, "sklearn": sklearn.__version__, "pyarrow": pa.__version__}
    rec.log("환경: " + ", ".join(f"{k} {v}" for k, v in env.items()) + f", seed {SEED}")

    rec.stage("1. 구현 자체 검사 (합성 데이터)")
    for n in self_test():
        rec.log("통과: " + n)

    rec.stage("2. 분할 계산 (시각·코어 컬럼만 사용)")
    v_idx, t_idx, kept = read_index(rec)
    T0, T1 = int(t_idx.min()), int(t_idx.max())
    cut1, cut2 = T0 + 0.70 * (T1 - T0), T0 + 0.85 * (T1 - T0)
    utc = lambda s: pd.to_datetime(s, unit="s").strftime("%Y-%m-%d %H:%M:%S UTC")
    rec.log(f"T0 = {T0} ({utc(T0)}), T1 = {T1} ({utc(T1)})")
    rec.log(f"cut1 = {cut1} ({utc(cut1)}), cut2 = {cut2} ({utc(cut2)})")

    grids, rows, n_coll, n_empty, n_slots = {}, [], 0, 0, 0
    for s, e in zip(*group_bounds(v_idx)):
        vm, t = int(v_idx[s]), t_idx[s:e]
        sl, keep = grid(t, int(t[0]))
        n_coll += int((~keep).sum())
        N = int(sl[-1]) + 1
        R = np.full(N, -1, np.int64)
        R[sl[keep]] = t[keep]
        P = R >= 0
        n_empty += int((~P).sum())
        n_slots += N
        tr, va, ev, _ = split_masks(R, cut1, cut2)
        ok = strict_mask(P)
        n_train_slots = int((P & (R < cut1)).sum())
        reason = "" if n_train_slots >= MIN_TRAIN_SLOTS else f"학습 활성 슬롯 {n_train_slots} < {MIN_TRAIN_SLOTS}"
        if not reason and not (ok & ev).any():
            reason = "유효한 평가 행 없음"
        rows.append({"vm_id": vm, "ts0": int(t[0]), "n_slots": N, "n_train_active": n_train_slots,
                     "n_train_rows": int((ok & tr).sum()), "n_val_rows": int((ok & va).sum()),
                     "n_eval_rows": int((ok & ev).sum()), "excluded": bool(reason), "reason": reason})
        if not reason:
            grids[vm] = R
    vm_tab = pd.DataFrame(rows)
    target_vms = vm_tab[~vm_tab.excluded]
    rec.log(f"격자: 슬롯 {n_slots:,}개, 빈 슬롯 {n_empty:,}개, 같은 슬롯 충돌로 뺀 행 {n_coll:,}개(첫 행 유지)")
    for why, g in vm_tab[vm_tab.excluded].groupby(vm_tab.reason.str.split(" ").str[0]):
        rec.log(f"§4 제외 ({why}…): VM {len(g)}개")
    rec.log(f"최종 대상 VM {len(target_vms):,}개 / 유효 행: 학습 {target_vms.n_train_rows.sum():,}, "
            f"검증 {target_vms.n_val_rows.sum():,}, 평가 {target_vms.n_eval_rows.sum():,}(행 수만 계산, 값 미사용)")
    vm_tab.to_csv(OUT_DATA / "vm_split_counts.csv", index=False)
    vm_tab[vm_tab.excluded].to_csv(OUT_DATA / "excluded_vms.csv", index=False)
    split_info = {"T0": T0, "T1": T1, "cut1": cut1, "cut2": cut2, "n_vm_input": len(kept),
                  "n_vm_target": len(target_vms), "n_empty_slots": n_empty, "n_slot_collisions": n_coll,
                  "rows": {k: int(target_vms[f"n_{k}_rows"].sum()) for k in ("train", "val", "eval")}}
    (OUT_DATA / "split_info.json").write_text(json.dumps(split_info, indent=2, ensure_ascii=False), encoding="utf-8")
    del v_idx, t_idx

    rec.stage("3. 검증 데이터 구성 (cut2 이전 값만 사용)")
    d = read_pre_cut2(cut2, kept)
    assert d.ts.max() < cut2, "평가 구간 값이 적재됨"
    assert (d.disk >= 0).all(), "디스크 값에 음수가 있어 log1p 적용 불가"
    ts0 = vm_tab.set_index("vm_id").ts0
    slot = np.rint((d.ts.to_numpy() - d.vm.map(ts0).to_numpy()) / STEP_SEC).astype(np.int64)
    same = (d.vm.to_numpy()[1:] == d.vm.to_numpy()[:-1]) & (slot[1:] == slot[:-1])
    keep = np.r_[True, ~same]
    d, slot = d[keep].reset_index(drop=True), slot[keep]
    panel = pa.table({"vm_id": d.vm.to_numpy(), "ts_s": d.ts.to_numpy(), "slot": slot, "cores": d.cores.to_numpy(),
                      "cpu_pct": d.cpu.to_numpy(), "disk_read_kbs": d.disk.to_numpy()})
    pq.write_table(panel, OUT_DATA / "panel_pre_cut2.parquet", compression="zstd")
    del panel
    rec.log(f"cut2 이전 활성 행 {len(d):,}개 적재, 최대 ts = {int(d.ts.max())} < cut2. "
            "`panel_pre_cut2.parquet` 저장(정제본은 읽기 전용)")

    rec.stage("4. 피처·타깃 생성")
    n_tr, n_va = int(target_vms.n_train_rows.sum()), int(target_vms.n_val_rows.sum())
    p = len(FEATURES)
    Xtr, ytr, vtr, etr = np.empty((n_tr, p)), np.empty(n_tr), np.empty(n_tr, np.int32), np.empty(n_tr, np.int64)
    Xva, yva, vva, eva, sva = (np.empty((n_va, p)), np.empty(n_va), np.empty(n_va, np.int32),
                               np.empty(n_va, np.int64), np.empty(n_va, np.int64))
    vms = target_vms.vm_id.to_numpy()
    pos = {int(v): i for i, v in enumerate(vms)}
    b0, stats = np.empty(len(vms)), np.empty((len(vms), 4))
    series, i_tr, i_va = {}, 0, 0
    bounds = dict(zip(d.vm.to_numpy()[group_bounds(d.vm.to_numpy())[0]], zip(*group_bounds(d.vm.to_numpy()))))
    for vm in vms:
        vm = int(vm)
        s, e = bounds[vm]
        R = grids[vm]
        N = len(R)
        sl = slot[s:e]
        assert (R[sl] == d.ts.to_numpy()[s:e]).all()
        x, disk, cores = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
        x[sl], disk[sl], cores[sl] = d.cpu.to_numpy()[s:e], d.disk.to_numpy()[s:e], d.cores.to_numpy()[s:e]
        F, y = dynamic_features(x, disk, R)
        st = vm_statistics(x, R, cores, cut1)
        tr, va, _, end = split_masks(R, cut1, cut2)
        ok = ~np.isnan(F).any(1) & ~np.isnan(y)
        assert np.array_equal(ok & (tr | va), strict_mask(R >= 0) & (tr | va)), f"VM {vm}: 값·측정 마스크 불일치"
        j = pos[vm]
        stats[j] = st
        b0[j] = np.median(y[tr & ~np.isnan(y)])
        a, b = np.flatnonzero(ok & tr), np.flatnonzero(ok & va)
        Xtr[i_tr:i_tr + len(a), :len(DYNAMIC)] = F[a]
        Xtr[i_tr:i_tr + len(a), len(DYNAMIC):] = st
        ytr[i_tr:i_tr + len(a)], vtr[i_tr:i_tr + len(a)], etr[i_tr:i_tr + len(a)] = y[a], j, end[a]
        Xva[i_va:i_va + len(b), :len(DYNAMIC)] = F[b]
        Xva[i_va:i_va + len(b), len(DYNAMIC):] = st
        yva[i_va:i_va + len(b)], vva[i_va:i_va + len(b)] = y[b], j
        eva[i_va:i_va + len(b)], sva[i_va:i_va + len(b)] = end[b], R[b]
        i_tr += len(a)
        i_va += len(b)
        series[vm] = (x, disk, cores)
    assert i_tr == n_tr and i_va == n_va
    rec.log(f"학습 행렬 {Xtr.shape}, 검증 행렬 {Xva.shape}, 피처 {p}개, NaN 없음: "
            f"{not np.isnan(Xtr).any() and not np.isnan(Xva).any()}")

    rec.stage("5. 누수 검사 G3 ①·②")
    assert etr.max() < cut1 and eva.max() < cut2 and sva.min() >= cut1
    rec.log(f"G3① 통과: 학습 타깃 창 끝 최대 {int(etr.max())} < cut1, 검증 타깃 창 끝 최대 {int(eva.max())} < cut2, "
            f"검증 행 시작 최소 {int(sva.min())} ≥ cut1")
    checked_dyn, checked_stat = 0, 0
    for vm in rng.choice(vms, size=min(100, len(vms)), replace=False):
        vm = int(vm)
        x, disk, cores = series[vm]
        R = grids[vm]
        F, _ = dynamic_features(x, disk, R)
        base_stat = vm_statistics(x, R, cores, cut1)
        tr, va, _, _ = split_masks(R, cut1, cut2)
        ok = strict_mask(R >= 0)
        for mask, is_val in ((ok & tr, False), (ok & va, True)):
            ids = np.flatnonzero(mask)
            for t in rng.choice(ids, size=min(5, len(ids)), replace=False) if len(ids) else []:
                x2, d2 = x.copy(), disk.copy()
                x2[t + 1:] += rng.uniform(1, 50, len(x) - t - 1)
                d2[t + 1:] += rng.uniform(1, 50, len(x) - t - 1)
                F2, _ = dynamic_features(x2, d2, R)
                assert np.array_equal(F[t], F2[t], equal_nan=True), f"VM {vm} t={t}: 동적 피처가 미래 값에 반응"
                checked_dyn += 1
                if is_val:
                    assert np.array_equal(base_stat, vm_statistics(x2, R, cores, cut1)), "VM 통계가 cut1 이후 값에 반응"
                    checked_stat += 1
    rec.log(f"G3② 통과: 실제 데이터 {checked_dyn}개 행에서 t 이후 값을 바꿔도 동적 피처 불변, "
            f"검증 행 {checked_stat}개에서 VM 통계 불변")
    rec.log("주의: VM 통계는 계획서대로 학습 구간 전체로 계산하므로, 학습 행 입장에서는 같은 구간의 뒤쪽 값을 포함한다. "
            "검증 행에는 이 영향이 없다.")
    del series

    rec.stage("6. 기준선과 B* 선택 (검증 구간)")
    preds = {"B0": b0[vva], "B1": Xva[:, IDX["max_6"]].copy(), "B2": Xva[:, IDX["y_lag288"]].copy(),
             "B3": Xva[:, IDX["y_med7"]].copy()}
    nvm = len(vms)
    rule_mae = np.column_stack([per_vm_mae(np.abs(preds[r] - yva), vva, nvm) for r in RULES])
    pick = rule_mae.argmin(axis=1)  # 동률이면 앞선 규칙(더 단순한 규칙)
    preds["B*"] = np.choose(pick[vva], [preds[r] for r in RULES])
    bstar = pd.DataFrame({"vm_id": vms, "selected_rule": np.array(RULES)[pick],
                          "val_mae_selected": rule_mae[np.arange(nvm), pick],
                          **{f"val_mae_{r}": rule_mae[:, i] for i, r in enumerate(RULES)}})
    bstar_path = OUT / "bstar_selection.csv"
    bstar.to_csv(bstar_path, index=False)
    bstar_sha = sha256(bstar_path)
    counts = bstar.selected_rule.value_counts().reindex(RULES, fill_value=0)
    rec.log("B* 선택 분포: " + ", ".join(f"{k} {int(v)}개" for k, v in counts.items()))
    rec.log(f"`bstar_selection.csv` 저장, SHA-256 `{bstar_sha[:12]}…`")

    rec.stage("7. M1 Ridge 학습과 α 선택")
    mu_y = ytr.mean()
    Ztr = ridge_design(Xtr)
    mu, sd = Ztr.mean(0), Ztr.std(0)
    sd[sd == 0] = 1.0
    Ztr = (Ztr - mu) / sd
    Zva = (ridge_design(Xva) - mu) / sd
    ZtZ = Ztr.T @ Ztr
    Zty = Ztr.T @ (ytr - mu_y)
    alpha_rows, best = [], None
    for al in ALPHAS:
        coef = ridge_solve(ZtZ, Zty, al)
        pv = Zva @ coef + mu_y
        m = float(np.abs(pv - yva).mean())
        alpha_rows.append({"alpha": al, "val_MAE": m})
        rec.log(f"α = {al:g}: 검증 MAE {m:.6f}")
        if best is None or m < best[1]:
            best = (al, m, coef, pv)
    alpha, _, coef, preds["M1"] = best
    rec.log(f"선택된 α = {alpha:g}")
    pd.DataFrame(alpha_rows).to_csv(OUT / "ridge_alpha_search.csv", index=False)
    pd.DataFrame({"feature": FEATURES, "coef_standardized": coef, "train_mean": mu, "train_std": sd}).to_csv(
        OUT / "ridge_coefficients.csv", index=False)

    rec.stage("8. 타깃 섞기 검사 G3 ③ (검증 구간 사전 점검)")
    y_shuf = ytr.copy()
    for s, e in zip(*group_bounds(vtr)):
        y_shuf[s:e] = rng.permutation(y_shuf[s:e])
    shuf_coef = ridge_solve(ZtZ, Ztr.T @ (y_shuf - mu_y), alpha)
    shuf_pred = Zva @ shuf_coef + mu_y
    shuf_mae = float(np.abs(shuf_pred - yva).mean())
    b0_mae = float(np.abs(preds["B0"] - yva).mean())
    rec.log(f"VM 안에서 학습 타깃을 섞은 Ridge의 검증 MAE {shuf_mae:.4f}, B0 {b0_mae:.4f}, 실제 M1 "
            f"{float(np.abs(preds['M1'] - yva).mean()):.4f}")
    del Ztr, Zva, y_shuf

    if args.skip_hgb:
        rec.stage("9. 참고 모델 HistGradientBoosting: 건너뜀")
    else:
        rec.stage("9. 참고 모델 HistGradientBoosting (판정 미사용)")
        t_h = time.time()
        hgb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.1,
                                            max_leaf_nodes=63, min_samples_leaf=50, random_state=0)
        hgb.fit(Xtr, ytr)
        preds["HGB"] = hgb.predict(Xva)
        rec.log(f"학습 행 {len(ytr):,}개 전체 사용, 반복 {hgb.n_iter_}회, {time.time() - t_h:.0f}초, "
                f"검증 MAE {float(np.abs(preds['HGB'] - yva).mean()):.4f}")

    rec.stage("10. 검증 구간 결과")
    order = [k for k in ("B0", "B1", "B2", "B3", "B*", "M1", "HGB") if k in preds]
    preds = {k: preds[k] for k in order}
    overall = score(yva, preds, vva, nvm)
    overall.to_csv(OUT / "val_metrics.csv", index=False)
    rec.write("\n**전체 (검증 구간)**")
    rec.table(overall[["모델", "MAE", "개선율_vs_B1", "개선율_vs_Bstar", "VM별MAE_중앙값", "승률_vs_B1", "승률_vs_Bstar"]])
    rec.write("**할당 위험 지표**")
    rec.table(overall[["모델", "과소예측비율", "급증구간MAE", "RMSE"]])

    m_vm = stats[:, 1]
    grp = np.select([m_vm < 1, m_vm < 5, m_vm <= 20], [0, 1, 2], default=3)
    frames = []
    for g, name in enumerate(GROUPS):
        idx = np.flatnonzero(grp[vva] == g)
        if len(idx) == 0:
            continue
        f = score(yva, preds, vva, nvm, idx)
        f.insert(0, "부하그룹", name)
        f.insert(1, "VM수", int((grp == g).sum()))
        f.insert(2, "행수", len(idx))
        frames.append(f)
    by_group = pd.concat(frames, ignore_index=True)
    by_group.to_csv(OUT / "val_metrics_by_load_group.csv", index=False)
    rec.write("**부하 그룹별 M1 (학습 구간 평균 CPU% 기준)**")
    rec.table(by_group[by_group.모델 == "M1"][["부하그룹", "VM수", "행수", "MAE", "개선율_vs_B1", "개선율_vs_Bstar",
                                              "승률_vs_B1", "승률_vs_Bstar", "과소예측비율"]])

    per_vm = pd.DataFrame({"vm_id": vms, "load_group": np.array(GROUPS)[grp], "train_mean_cpu": m_vm,
                           "n_val_rows": np.bincount(vva, minlength=nvm), "selected_rule": np.array(RULES)[pick]})
    for k, pr in preds.items():
        per_vm[f"mae_{k}"] = per_vm_mae(np.abs(pr - yva), vva, nvm)
    per_vm.to_csv(OUT / "val_per_vm.csv", index=False)

    boot = {"M1-B1": bootstrap(preds["M1"], preds["B1"], yva, vva, nvm, rng),
            "M1-B*": bootstrap(preds["M1"], preds["B*"], yva, vva, nvm, rng)}
    if "HGB" in preds:
        boot["HGB-M1"] = bootstrap(preds["HGB"], preds["M1"], yva, vva, nvm, rng)
    rec.write(f"**VM 부트스트랩 {N_BOOT}회: MAE 차이와 95% 구간 (음수면 앞쪽 모델이 더 좋음)**")
    rec.table(pd.DataFrame([{"비교": k, "차이": v["diff"], "하한": v["ci_low"], "상한": v["ci_high"]} for k, v in boot.items()]))

    mae = dict(zip(overall.모델, overall.MAE))
    checks = [
        ("G1 신호 존재", "B1 MAE < B0 MAE", f"{mae['B1']:.4f} < {mae['B0']:.4f}", mae["B1"] < mae["B0"]),
        ("G2① 검증 구간", "M1 MAE < B1 MAE", f"{mae['M1']:.4f} < {mae['B1']:.4f}", mae["M1"] < mae["B1"]),
        ("G2② 부트스트랩", "M1−B1 95% 상한 < 0", f"상한 {boot['M1-B1']['ci_high']:.4f}", boot["M1-B1"]["ci_high"] < 0),
        ("G3① 경계", "코드 assert", "통과", True),
        ("G3② 미래 불변", "실제 데이터 행 검사", f"{checked_dyn}행 통과", True),
        ("G3③ 타깃 섞기", "섞은 모델 MAE ≥ B0 MAE", f"{shuf_mae:.4f} ≥ {b0_mae:.4f}", shuf_mae >= b0_mae),
    ]
    rec.write("**관문 사전 점검 (검증 구간 기준이며 공식 판정이 아님)**")
    rec.table(pd.DataFrame([{"항목": a, "조건": b, "값": c, "검증 구간 결과": "통과" if ok else "불통과"}
                            for a, b, c, ok in checks]))
    fit_possible = bool(mae["M1"] < mae["B1"])
    rec.log("최종 판정: 미판정. G1, G2①의 평가 구간 절반, G2②, G3③의 공식 결과는 평가 구간을 열어야 나온다.")
    if not fit_possible:
        rec.log("G2①은 검증·평가 두 구간 모두 통과해야 하는데 검증 구간에서 불통과했다. "
                "따라서 현재 M1과 피처로는 평가 결과와 관계없이 '적합' 판정이 나올 수 없다.")

    gates = {"status": "미판정 (평가 구간 미개봉)", "official": False, "basis": "validation",
             "fit_verdict_still_possible": fit_possible,
             "checks": [{"item": a, "condition": b, "value": c, "pass_on_validation": bool(ok)} for a, b, c, ok in checks],
             "bootstrap": boot, "shuffle_val_mae": shuf_mae, "alpha": alpha}
    (OUT / "gate_precheck_validation.json").write_text(json.dumps(gates, indent=2, ensure_ascii=False), encoding="utf-8")

    rec.stage("11. 마무리 확인")
    assert sha256(CLEAN_CSV) == CLEAN_SHA
    rec.log("실행 후에도 정제 CSV 체크섬 동일")
    manifest = {"finished": dt.datetime.now().isoformat(timespec="seconds"), "env": env, "seed": SEED,
                "clean_csv_sha256": csv_sha, "plan_sha256": plan_sha, "plan_section7_sha256": sec7_sha,
                "bstar_selection_sha256": bstar_sha, "script_sha256": sha256(Path(__file__)),
                "evaluation_values_used": False,
                "evaluation_values_note": "CSV 배치 파싱 직후 ts >= cut2 행을 버림. 시각·코어 수만 VM 제외와 행 수 계산에 사용",
                "features": FEATURES, "split": split_info}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    rec.log(f"완료. 총 {time.time() - rec.t0:.0f}초")


if __name__ == "__main__":
    main()
