"""Phase 3 — 회귀 모델 학습과 검증 구간 비교 (docs/SDD/sdd-phase3-models.v1.md).

    python3 src/ml/models.py   # 성공 0, 입력 오류 1, Phase 2 대조 미통과 2, 타깃 섞기 검사 실패 3
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

if __package__ in (None, ""):  # 스크립트로 실행할 때 src/를 경로에 넣는다
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.baselines import BASELINES, baseline_predictions, comparison_mask
from ml.dataset import (
    DEFAULT_OUT,
    DEFAULT_RESULTS,
    FEATURES,
    ROOT,
    SEED,
    _atomic_write,
    content_sha256,
    file_sha256,
)
from ml.metrics import mae, report

# ── 상수 (SDD §5.1) ─────────────────────────────────────────────
LAD_MAX_ITER: int = 40
LAD_TOL: float = 1e-5
LAD_DELTA: float = 1e-4
LAD_STALL: int = 2
RIDGE_ALPHA: float = 0.1
HGB_PARAMS: dict = {"loss": "absolute_error", "max_iter": 300, "learning_rate": 0.1, "max_leaf_nodes": 63,
                     "min_samples_leaf": 50, "early_stopping": True, "random_state": SEED}
SHUFFLE_MARGIN: float = 0.95
MODELS: tuple[str, ...] = ("LAD", "Ridge", "HGB")
DEFAULT_MODELS_OUT: Path = ROOT / "data" / "interim" / "ml_models_v1.joblib"

NUMERIC: list[str] = [f for f in FEATURES if f != "dow"]
DOW_COLUMNS: list[str] = [f"dow_{d}" for d in range(1, 7)]  # dow_0은 기준 범주
_CHUNK = 500_000


# ── 선형 설계 행렬 (결정 B) ─────────────────────────────────────
@dataclass(frozen=True)
class LinearDesign:
    columns: list[str]          # 표준화 후 남은 열 이름 (최대 43개)
    mean: np.ndarray            # float64, len(columns)
    std: np.ndarray             # float64, len(columns)
    dropped: list[str]          # 표준편차 0으로 뺀 열


def _raw_linear(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    num = df[NUMERIC].to_numpy(dtype=np.float64)
    dow = df["dow"].to_numpy().astype(np.int64)
    onehot = (dow[:, None] == np.arange(1, 7)[None, :]).astype(np.float64)
    return np.hstack([num, onehot]), NUMERIC + DOW_COLUMNS


def fit_design(train: pd.DataFrame) -> LinearDesign:
    """학습 행만으로 원-핫 열 구성과 표준화 통계를 정한다 (결정 B)."""
    a, cols = _raw_linear(train)
    mean, std = a.mean(axis=0), a.std(axis=0)
    keep = std > 0
    return LinearDesign(columns=[c for c, k in zip(cols, keep) if k], mean=mean[keep], std=std[keep],
                        dropped=[c for c, k in zip(cols, keep) if not k])


def transform(design: LinearDesign, df: pd.DataFrame) -> np.ndarray:
    """float64 (len(df), len(design.columns)). 절편 열은 넣지 않는다."""
    a, cols = _raw_linear(df)
    idx = [cols.index(c) for c in design.columns]
    return (a[:, idx] - design.mean) / design.std


# ── LAD (IRLS, 결정 A) ──────────────────────────────────────────
def predict_lad(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    return coef[0] + X @ coef[1:]


def _weighted_solve(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """절편 열을 붙인 가중 정규방정식을 행 청크로 쌓아 lstsq로 푼다."""
    p = X.shape[1] + 1
    ztwz = np.zeros((p, p))
    ztwy = np.zeros(p)
    for s in range(0, len(y), _CHUNK):
        e = min(s + _CHUNK, len(y))
        z = np.hstack([np.ones((e - s, 1)), X[s:e]])
        wz = z * w[s:e, None]
        ztwz += z.T @ wz
        ztwy += wz.T @ y[s:e]
    return np.linalg.lstsq(ztwz, ztwy, rcond=None)[0]


def fit_lad(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """X에 절편 열을 붙여 IRLS로 푼다. 반환: (계수[절편, 열...], {"iters", "converged", "objective"}).
    objective = mean(|y − ŷ|). 가중 정규방정식은 np.linalg.lstsq로 푼다. 행 방향 청크 계산을 허용한다."""
    y = np.asarray(y, dtype=np.float64)
    coef = _weighted_solve(X, y, np.ones(len(y)))  # 시작점: 최소제곱
    res = y - predict_lad(coef, X)
    obj = float(np.mean(np.abs(res)))
    best_obj, best_coef = obj, coef
    stall, it, converged = 0, 0, False
    for it in range(1, LAD_MAX_ITER + 1):
        coef = _weighted_solve(X, y, 1.0 / np.maximum(np.abs(res), LAD_DELTA))
        res = y - predict_lad(coef, X)
        new_obj = float(np.mean(np.abs(res)))
        improved = (obj - new_obj) / obj if obj > 0 else 0.0
        if new_obj < best_obj:
            best_obj, best_coef = new_obj, coef
        stall = stall + 1 if improved < LAD_TOL else 0
        obj = new_obj
        if stall >= LAD_STALL:
            converged = True
            break
    return best_coef, {"iters": it, "converged": converged, "objective": best_obj}


def shuffle_within_vm(y: np.ndarray, vm_id: np.ndarray, seed: int = SEED) -> np.ndarray:
    """VM마다 y의 순서를 섞는다. VM별 값의 다중집합은 그대로."""
    y = np.asarray(y)
    vm_id = np.asarray(vm_id)
    rng = np.random.default_rng(seed)
    order = np.argsort(vm_id, kind="stable")
    v = vm_id[order]
    starts = np.flatnonzero(np.concatenate([[True], v[1:] != v[:-1]]))
    ends = np.concatenate([starts[1:], [len(v)]])
    out = y.copy()
    for s, e in zip(starts, ends):
        idx = order[s:e]
        out[idx] = y[idx][rng.permutation(e - s)]
    return out


# ── 학습·예측 ───────────────────────────────────────────────────
def train_models(df: pd.DataFrame) -> dict:
    """df: Phase 1 테이블 전체. split == "train" 행만으로 학습한다.
    반환 키: design, lad_coef, lad_info, ridge, hgb, lad_shuf_coef, lad_shuf_info, fit_seconds."""
    train = df.loc[(df["split"] == "train").to_numpy()]
    y = train["y"].to_numpy(dtype=np.float64)
    design = fit_design(train)
    X = transform(design, train)
    seconds: dict[str, float] = {}

    t = time.time()
    lad_coef, lad_info = fit_lad(X, y)
    seconds["LAD"] = round(time.time() - t, 1)

    t = time.time()
    ridge = Ridge(alpha=RIDGE_ALPHA).fit(X, y)
    seconds["Ridge"] = round(time.time() - t, 1)

    t = time.time()
    hgb = HistGradientBoostingRegressor(**HGB_PARAMS).fit(train[FEATURES].to_numpy(dtype=np.float32), y)
    seconds["HGB"] = round(time.time() - t, 1)

    t = time.time()
    lad_shuf_coef, lad_shuf_info = fit_lad(X, shuffle_within_vm(y, train["vm_id"].to_numpy()))
    seconds["LAD_shuf"] = round(time.time() - t, 1)

    return {"design": design, "lad_coef": lad_coef, "lad_info": lad_info, "ridge": ridge, "hgb": hgb,
            "lad_shuf_coef": lad_shuf_coef, "lad_shuf_info": lad_shuf_info, "fit_seconds": seconds}


def predict_models(models: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """{"LAD", "Ridge", "HGB", "LAD_shuf"} → float64 예측, 길이 len(df)."""
    X = transform(models["design"], df)
    return {
        "LAD": predict_lad(models["lad_coef"], X),
        "Ridge": models["ridge"].predict(X).astype(np.float64),
        "HGB": models["hgb"].predict(df[FEATURES].to_numpy(dtype=np.float32)).astype(np.float64),
        "LAD_shuf": predict_lad(models["lad_shuf_coef"], X),
    }


# ── CLI ─────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    """CLI. 성공 0, 입력 오류 1, Phase 2 대조 미통과 2, 타깃 섞기 검사 실패 3."""
    p = argparse.ArgumentParser(description="Phase 3 회귀 모델 학습과 검증 구간 비교 (SDD v1)")
    p.add_argument("--dataset", type=Path, default=DEFAULT_OUT)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--models-out", type=Path, default=DEFAULT_MODELS_OUT)
    args = p.parse_args(argv)
    out = args.results_dir

    try:
        summary = json.loads((out / "dataset_summary.json").read_text(encoding="utf-8"))
        df = pd.read_pickle(args.dataset)
    except FileNotFoundError as e:
        print(f"입력 파일이 없다: {e}", file=sys.stderr)
        return 1
    digest = content_sha256(df)
    if digest != summary["content_sha256"]:
        print(f"데이터셋 해시 불일치: {digest} != {summary['content_sha256']}", file=sys.stderr)
        return 1
    cc_path = out / "crosscheck.json"
    if not cc_path.exists() or json.loads(cc_path.read_text(encoding="utf-8")).get("pass") is not True:
        print("Phase 2 대조(crosscheck.json)가 통과 상태가 아니다", file=sys.stderr)
        return 2

    t0 = time.time()
    models = train_models(df)
    pm = predict_models(models, df)
    preds = {**baseline_predictions(df), **{m: pm[m] for m in MODELS}}
    mask = comparison_mask(df, preds)
    rows = df.loc[mask, ["vm_id", "y", "vm_cpu_mean"]].reset_index(drop=True)
    order = list(BASELINES) + list(MODELS)
    overall, by_group, per_vm = report(rows, {k: preds[k][mask] for k in order}, ref="B1")

    b0_mae = float(overall.set_index("model").loc["B0", "mae"])
    shuf_mae = mae(rows["y"].to_numpy(), pm["LAD_shuf"][mask])
    shuffle_check = {"lad_shuf_mae": shuf_mae, "b0_mae": b0_mae, "threshold": SHUFFLE_MARGIN * b0_mae,
                     "pass": bool(shuf_mae >= SHUFFLE_MARGIN * b0_mae), "lad_shuf_info": models["lad_shuf_info"]}

    bundle = {k: models[k] for k in ("design", "lad_coef", "ridge", "hgb")}
    _atomic_write(args.models_out, lambda f: joblib.dump(bundle, f))
    design: LinearDesign = models["design"]
    coefs = pd.DataFrame({"term": ["intercept"] + design.columns, "coef": models["lad_coef"]})
    ov = overall.set_index("model")
    vs_b1 = {m: {"mae": float(ov.loc[m, "mae"]), "improvement_vs_B1": float(ov.loc[m, "improvement_vs_ref"]),
                 "beats_b1": bool(ov.loc[m, "improvement_vs_ref"] > 0)} for m in MODELS}
    result = {
        "dataset_content_sha256": digest,
        "n_train_rows": int((df["split"] == "train").sum()),
        "n_comparison_rows": int(mask.sum()),
        "design": {"columns": design.columns, "dropped": design.dropped},
        "lad": models["lad_info"],
        "ridge_alpha": RIDGE_ALPHA,
        "hgb": {"params": HGB_PARAMS, "n_iter_": int(models["hgb"].n_iter_)},
        "fit_seconds": models["fit_seconds"],
        "shuffle_check": shuffle_check,
        "vs_b1": vs_b1,
        "models_file_sha256": file_sha256(args.models_out),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__},
        "elapsed_sec": round(time.time() - t0, 1),
    }

    _atomic_write(out / "models_val.csv", lambda f: overall.to_csv(f, index=False))
    _atomic_write(out / "models_val_by_load_group.csv", lambda f: by_group.to_csv(f, index=False))
    _atomic_write(out / "models_val_per_vm.csv", lambda f: per_vm.to_csv(f, index=False))
    _atomic_write(out / "lad_coefficients.csv", lambda f: coefs.to_csv(f, index=False))
    _atomic_write(out / "models_summary.json",
                  lambda f: f.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"))

    print(overall.to_string(index=False))
    print(json.dumps({"shuffle_check": {k: shuffle_check[k] for k in ("lad_shuf_mae", "threshold", "pass")},
                      "fit_seconds": models["fit_seconds"], "lad": models["lad_info"],
                      "hgb_n_iter": result["hgb"]["n_iter_"]}, ensure_ascii=False))
    return 0 if shuffle_check["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
