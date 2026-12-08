"""지표 함수와 비교 보고표 (docs/SDD/sdd-phase2-baselines.v1.md §5.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

LOAD_BINS: tuple[float, ...] = (0.0, 1.0, 5.0, 20.0, float("inf"))
LOAD_LABELS: tuple[str, ...] = ("lt1", "1to5", "5to20", "ge20")


def _pair(y: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if y.shape != pred.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError(f"y와 pred는 길이가 같은 1차원 배열이어야 한다: {y.shape} vs {pred.shape}")
    if np.isnan(y).any() or np.isnan(pred).any():
        raise ValueError("NaN이 있다. 비교 행 마스크를 먼저 적용할 것")
    return y, pred


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    y, pred = _pair(y, pred)
    return float(np.mean(np.abs(y - pred)))


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    y, pred = _pair(y, pred)
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def under_rate(y: np.ndarray, pred: np.ndarray) -> float:
    """mean(pred < y). 과소 예측 비율."""
    y, pred = _pair(y, pred)
    return float(np.mean(pred < y))


def load_group(vm_cpu_mean: np.ndarray) -> np.ndarray:
    """LOAD_LABELS 중 하나(object 배열). 구간은 [a, b)."""
    v = np.asarray(vm_cpu_mean, dtype=np.float64)
    if np.isnan(v).any():
        raise ValueError("vm_cpu_mean에 NaN이 있다")
    idx = np.searchsorted(np.asarray(LOAD_BINS[1:-1]), v, side="right")
    return np.asarray(LOAD_LABELS, dtype=object)[idx]


def _improvement(m: float, ref: float) -> float:
    """1 − m / ref. ref가 0이면 NaN."""
    return 1.0 - m / ref if ref > 0 else float("nan")


def report(rows: pd.DataFrame, preds: dict[str, np.ndarray], ref: str = "B1"
           ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """rows: 비교 행만 (컬럼 vm_id, y, vm_cpu_mean). preds 값은 rows와 같은 길이.
    반환:
      overall  [model, n_rows, mae, rmse, under_rate, improvement_vs_ref, vm_median_mae]
      by_group [model, load_group, n_rows, n_vms, mae, under_rate, improvement_vs_ref]
      per_vm   [vm_id, model, n_rows, mae]
    improvement_vs_ref = 1 − mae / mae_ref (같은 그룹 안에서)."""
    if ref not in preds:
        raise ValueError(f"기준 모델 {ref}가 preds에 없다")
    y = rows["y"].to_numpy(dtype=np.float64)
    vm = rows["vm_id"].to_numpy()
    group = load_group(rows["vm_cpu_mean"].to_numpy())
    models = list(preds)
    for name in models:
        _pair(y, preds[name])

    err = pd.DataFrame({name: np.abs(y - np.asarray(preds[name], dtype=np.float64)) for name in models})
    err["vm_id"] = vm
    by_vm = err.groupby("vm_id", sort=True)
    vm_mae = by_vm[models].mean()
    vm_n = by_vm.size()

    per_vm = (vm_mae.reset_index().melt(id_vars="vm_id", var_name="model", value_name="mae")
              .assign(n_rows=lambda d: d["vm_id"].map(vm_n).astype(np.int64)))
    per_vm["model"] = pd.Categorical(per_vm["model"], categories=models)
    per_vm = (per_vm.sort_values(["vm_id", "model"], kind="stable")
              .astype({"model": str})[["vm_id", "model", "n_rows", "mae"]].reset_index(drop=True))

    overall_rows = []
    ref_mae = mae(y, preds[ref])
    for name in models:
        m = mae(y, preds[name])
        overall_rows.append({
            "model": name, "n_rows": len(y), "mae": m, "rmse": rmse(y, preds[name]),
            "under_rate": under_rate(y, preds[name]), "improvement_vs_ref": _improvement(m, ref_mae),
            "vm_median_mae": float(vm_mae[name].median()),
        })
    overall = pd.DataFrame(overall_rows)

    group_rows = []
    for name in models:
        for label in LOAD_LABELS:
            g = group == label
            if not g.any():
                continue
            m = mae(y[g], preds[name][g])
            group_rows.append({
                "model": name, "load_group": label, "n_rows": int(g.sum()), "n_vms": len(np.unique(vm[g])),
                "mae": m, "under_rate": under_rate(y[g], preds[name][g]),
                "improvement_vs_ref": _improvement(m, mae(y[g], preds[ref][g])),
            })
    by_group = pd.DataFrame(group_rows)
    return overall, by_group, per_vm
