"""Phase 4 — 평가 구간 1회 실행 (docs/SDD/sdd-phase4-evaluate.v1.md).

    python3 src/ml/evaluate.py --rehearse    # 검증 구간 재현 (평가 값을 가린 채, 몇 번이든)
    python3 src/ml/evaluate.py --open-eval   # 평가 구간 1회 (잠금 파일 생성)

종료 코드: 0 성공, 1 입력 오류, 2 예행 미통과, 4 이미 열림, 5 정합성 검사 실패, 6 예행 불일치.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if __package__ in (None, ""):  # 스크립트로 실행할 때 src/를 경로에 넣는다
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.baselines import baseline_predictions
from ml.dataset import (
    CUT2,
    DEFAULT_INPUT,
    DEFAULT_OUT,
    DEFAULT_RESULTS,
    FEATURES,
    INPUT_SHA256,
    ROOT,
    VALUE_COLUMNS,
    _atomic_write,
    _vm_bounds,
    assign_split,
    content_sha256,
    file_sha256,
    preprocess,
    read_raw,
    vm_rows,
)
from ml.metrics import report
from ml.models import DEFAULT_MODELS_OUT, LinearDesign, predict_lad, transform

# ── 상수 (SDD §5.1) ─────────────────────────────────────────────
LOCK_NAME: str = "EVALUATION_OPENED.lock"
LOCK_PATH: Path = DEFAULT_RESULTS / LOCK_NAME
REHEARSAL_TOL: float = 1e-9
PHASE1_CONTENT_SHA256: str = "fbc3b78555965cc67b4959a5720e3b7f010e301abc4bd5ea6cc94059fff4c52d"
MODELS_FILE_SHA256: str = "2188fb329d280631020e966d7328291b2c7b27495f5bdfcd85724bc29d01da71"
ORDER: tuple[str, ...] = ("B0", "B1", "B2", "B3", "LAD", "Ridge", "HGB")
MODEL_NAMES: tuple[str, ...] = ("LAD", "Ridge", "HGB")
SPLITS: list[str] = ["train", "val", "eval"]
SDD_PATH: str = "docs/SDD/sdd-phase4-evaluate.v1.md"
_COLUMNS: list[str] = ["vm_id", "slot", "ts", "ts_end", "split", "y"] + FEATURES


# ── 평가 행 생성 (C1) ───────────────────────────────────────────
def unmasked_frame(raw: pd.DataFrame, masked: pd.DataFrame) -> pd.DataFrame:
    """C1. raw에서 masked와 같은 행을 값을 가리지 않고 고른다. (vm_id, ts, cores) 불일치 시 ValueError."""
    vm = raw["vm_id"].to_numpy()
    ts = raw["ts"].to_numpy()
    dup = np.concatenate([[False], (vm[1:] == vm[:-1]) & (ts[1:] == ts[:-1])])
    df = raw.loc[~dup]
    df = df.loc[df["cores"].to_numpy() != 0]
    df = df.loc[df["vm_id"].isin(np.unique(masked["vm_id"].to_numpy()))].reset_index(drop=True)
    same = len(df) == len(masked) and all(
        np.array_equal(df[c].to_numpy(), masked[c].to_numpy()) for c in ("vm_id", "ts", "cores"))
    if not same:
        raise ValueError("값을 가리지 않은 프레임의 행 집합이 preprocess 결과와 다르다")
    return df


def build_rows(pre: pd.DataFrame) -> pd.DataFrame:
    """VM별 vm_rows를 이어 붙인다. 컬럼: vm_id, slot, ts, ts_end, y, FEATURES (NaN 허용, 필터 없음)."""
    vm = pre["vm_id"].to_numpy()
    ts = pre["ts"].to_numpy()
    cores = pre["cores"].to_numpy()
    vals = {c: pre[c].to_numpy() for c in VALUE_COLUMNS}
    parts = []
    for s, e in _vm_bounds(vm):
        rows = vm_rows(ts[s:e], cores[s:e], {c: v[s:e] for c, v in vals.items()})
        rows.insert(0, "vm_id", vm[s])
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def select_split(rows: pd.DataFrame, which: str) -> pd.DataFrame:
    """which ∈ {"train", "val", "eval"}. train·val은 assign_split, eval은 ts >= CUT2.
    y·피처 NaN 행 제외. split 컬럼(category: train, val, eval)을 붙인다."""
    ts = rows["ts"].to_numpy()
    ts_end = rows["ts_end"].to_numpy(dtype=np.float64)
    if which in ("train", "val"):
        keep = assign_split(ts, ts_end) == which
    elif which == "eval":
        keep = (ts >= CUT2) & ~np.isnan(ts_end)
    else:
        raise ValueError(f"알 수 없는 구간: {which}")
    keep &= rows[["y"] + FEATURES].notna().all(axis=1).to_numpy()
    out = rows.loc[keep].copy()
    out = out.astype({"vm_id": np.int32, "slot": np.int32, "ts": np.int64, "ts_end": np.int64, "y": np.float64})
    out[FEATURES] = out[FEATURES].astype(np.float32)
    out["split"] = pd.Categorical([which] * len(out), categories=SPLITS)
    return out[_COLUMNS].reset_index(drop=True)


def phase1_table(rows: pd.DataFrame) -> pd.DataFrame:
    """train + val 행을 Phase 1 테이블과 같은 형식으로 만든다 (정합성 검사용)."""
    out = pd.concat([select_split(rows, "train"), select_split(rows, "val")], ignore_index=True)
    out["split"] = pd.Categorical(out["split"].astype(str), categories=["train", "val"])
    return out.sort_values(["vm_id", "slot"], kind="stable").reset_index(drop=True)[_COLUMNS]


# ── 모델 (C3) ───────────────────────────────────────────────────
def load_models(path: Path, expected_sha256: str) -> dict:
    """체크섬이 다르면 ValueError. 반환: design, lad_coef, ridge, hgb."""
    digest = file_sha256(Path(path))
    if digest != expected_sha256:
        raise ValueError(f"모델 파일 체크섬 불일치: {digest} != {expected_sha256}")
    # Phase 3 모델 파일은 models.py를 스크립트로 실행해 저장해서 클래스가 `__main__.LinearDesign`으로
    # 기록되어 있다. 파일(체크섬)을 바꾸지 않고 읽기 위해 __main__에 같은 클래스를 연결한다.
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "LinearDesign"):
        main_mod.LinearDesign = LinearDesign
    return joblib.load(path)


def predict(models: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """C3. {"LAD", "Ridge", "HGB"} → float64."""
    X = transform(models["design"], df)
    return {
        "LAD": predict_lad(models["lad_coef"], X),
        "Ridge": models["ridge"].predict(X).astype(np.float64),
        "HGB": models["hgb"].predict(df[FEATURES].to_numpy(dtype=np.float32)).astype(np.float64),
    }


def _mask(df: pd.DataFrame, preds: dict[str, np.ndarray], which: str) -> np.ndarray:
    mask = (df["split"].astype(str) == which).to_numpy()
    for p in preds.values():
        mask &= np.isfinite(np.asarray(p, dtype=np.float64))
    return mask


def eval_mask(df: pd.DataFrame, preds: dict[str, np.ndarray]) -> np.ndarray:
    """C2. (split == "eval") & 모든 preds가 유한."""
    return _mask(df, preds, "eval")


def evaluate_rows(train: pd.DataFrame, target: pd.DataFrame, models: dict, which: str
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """train: Phase 1 학습 행(B0 계산용). target: 평가할 행(split == which).
    기준선 + 모델 예측 → 마스크 → report. 반환: (overall, by_group, per_vm, n_rows)."""
    both = pd.concat([train.assign(split=train["split"].astype(str)),
                      target.assign(split=target["split"].astype(str))], ignore_index=True)
    base = baseline_predictions(both)
    n_train = len(train)
    preds = {k: v[n_train:] for k, v in base.items()}
    preds.update(predict(models, target))
    mask = _mask(target, preds, which)
    rows = target.loc[mask, ["vm_id", "y", "vm_cpu_mean"]].reset_index(drop=True)
    overall, by_group, per_vm = report(rows, {k: preds[k][mask] for k in ORDER}, ref="B1")
    return overall, by_group, per_vm, int(mask.sum())


# ── CLI ─────────────────────────────────────────────────────────
def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _write_json(path: Path, obj: dict) -> None:
    _atomic_write(path, lambda f: f.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8"))


def _load_inputs(args) -> tuple[pd.DataFrame, dict, pd.DataFrame] | None:
    """입력·데이터셋·모델 체크섬을 확인하고 (raw, models, phase1 테이블)을 돌려준다. 실패하면 None."""
    try:
        if file_sha256(args.input) != INPUT_SHA256:
            print("입력 CSV 체크섬 불일치", file=sys.stderr)
            return None
        df1 = pd.read_pickle(args.dataset)
        if content_sha256(df1) != PHASE1_CONTENT_SHA256:
            print("Phase 1 데이터셋 해시 불일치", file=sys.stderr)
            return None
        models = load_models(args.models, MODELS_FILE_SHA256)
    except (FileNotFoundError, ValueError) as e:
        print(f"입력 오류: {e}", file=sys.stderr)
        return None
    return read_raw(args.input), models, df1


def _rehearse(args) -> int:
    t0 = time.time()
    loaded = _load_inputs(args)
    if loaded is None:
        return 1
    raw, models, df1 = loaded
    masked, _, _ = preprocess(raw)
    rows = build_rows(masked)
    rebuild_hash = content_sha256(phase1_table(rows))
    val = select_split(rows, "val")
    train = df1.loc[(df1["split"] == "train").to_numpy()]
    overall, _, _, n_rows = evaluate_rows(train, val, models, "val")

    ref = pd.read_csv(args.results_dir / "models_val.csv").set_index("model")
    ov = overall.set_index("model")
    diffs = {m: float(np.max(np.abs(ov.loc[list(ORDER), m].to_numpy() - ref.loc[list(ORDER), m].to_numpy())))
             for m in ("mae", "rmse", "under_rate")}
    same_rows = bool((ref.loc[list(ORDER), "n_rows"] == n_rows).all())
    ok = rebuild_hash == PHASE1_CONTENT_SHA256 and same_rows and all(d <= REHEARSAL_TOL for d in diffs.values())
    summary = {"pass": ok, "phase1_rebuild_hash": rebuild_hash, "phase1_rebuild_match": rebuild_hash == PHASE1_CONTENT_SHA256,
               "n_rows": n_rows, "n_rows_match": same_rows, "max_abs_diff": diffs, "tolerance": REHEARSAL_TOL,
               "eval_values_masked": True, "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
               "elapsed_sec": round(time.time() - t0, 1)}
    _write_json(args.results_dir / "rehearsal_summary.json", summary)
    print(overall.to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("pass", "phase1_rebuild_match", "n_rows", "max_abs_diff")},
                     ensure_ascii=False))
    return 0 if ok else 6


def _open_eval(args) -> int:
    lock_path = args.results_dir / LOCK_NAME
    if lock_path.exists():
        print(f"평가 구간은 이미 열렸다: {lock_path}", file=sys.stderr)
        return 4
    reh = args.results_dir / "rehearsal_summary.json"
    if not reh.exists() or json.loads(reh.read_text(encoding="utf-8")).get("pass") is not True:
        print("예행 연습(--rehearse)이 통과 상태가 아니다", file=sys.stderr)
        return 2
    t0 = time.time()
    loaded = _load_inputs(args)
    if loaded is None:
        return 1
    raw, models, df1 = loaded

    lock = {"opened_at_utc": datetime.now(UTC).isoformat(timespec="seconds"), "git_head": _git_head(),
            "models_file_sha256": MODELS_FILE_SHA256, "dataset_content_sha256": PHASE1_CONTENT_SHA256,
            "input_sha256": INPUT_SHA256, "sdd": SDD_PATH}
    _write_json(lock_path, lock)  # 이 시점부터 평가 구간이 열린 것으로 본다

    masked, _, _ = preprocess(raw)
    rows = build_rows(unmasked_frame(raw, masked))
    rebuild_hash = content_sha256(phase1_table(rows))
    consistency = {"rebuild_hash": rebuild_hash, "phase1_hash": PHASE1_CONTENT_SHA256,
                   "match": rebuild_hash == PHASE1_CONTENT_SHA256}
    if not consistency["match"]:
        _write_json(args.results_dir / "eval_summary.json", {"consistency": consistency, "lock": lock,
                                                              "note": "정합성 검사 실패. 평가 지표를 쓰지 않았다"})
        print("정합성 검사 실패: 평가 경로의 학습·검증 행이 Phase 1과 다르다", file=sys.stderr)
        return 5

    ev = select_split(rows, "eval")
    train = df1.loc[(df1["split"] == "train").to_numpy()]
    overall, by_group, per_vm, n_rows = evaluate_rows(train, ev, models, "eval")

    both = pd.concat([train.assign(split="train"), ev.assign(split="eval")], ignore_index=True)
    base = baseline_predictions(both)
    preds = {k: v[len(train):] for k, v in base.items()}
    preds.update(predict(models, ev))
    used = ev.loc[eval_mask(ev, preds)]
    day = pd.to_datetime(used["ts"], unit="s").dt.strftime("%Y-%m-%d")
    daily = {d: {"rows": len(g), "vms": int(g["vm_id"].nunique())} for d, g in used.groupby(day)}

    ov = overall.set_index("model")
    val = pd.read_csv(args.results_dir / "models_val.csv").set_index("model")
    prereg = {
        "b1_mae": float(ov.loc["B1", "mae"]),
        **{m: {"mae": float(ov.loc[m, "mae"]), "improvement_vs_B1": float(ov.loc[m, "improvement_vs_ref"]),
               "val_improvement_vs_B1": float(val.loc[m, "improvement_vs_ref"]),
               "verdict": "supported" if ov.loc[m, "mae"] < ov.loc["B1", "mae"] else "not_supported"}
           for m in ("HGB", "LAD")},
        "primary": "HGB < B1",
        "secondary": "LAD < B1",
    }
    summary = {"n_eval_rows": n_rows, "n_eval_vms": int(used["vm_id"].nunique()), "daily": daily,
               "consistency": consistency, "preregistered": prereg, "teammate_opened_eval": "unknown",
               "lock": lock,
               "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
               "elapsed_sec": round(time.time() - t0, 1)}
    out = args.results_dir
    _atomic_write(out / "eval.csv", lambda f: overall.to_csv(f, index=False))
    _atomic_write(out / "eval_by_load_group.csv", lambda f: by_group.to_csv(f, index=False))
    _atomic_write(out / "eval_per_vm.csv", lambda f: per_vm.to_csv(f, index=False))
    _write_json(out / "eval_summary.json", summary)
    print(overall.to_string(index=False))
    print(json.dumps({"preregistered": prereg, "n_eval_rows": n_rows, "n_eval_vms": summary["n_eval_vms"]},
                     ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    """--rehearse 또는 --open-eval. 종료 코드: 0 성공, 1 입력 오류, 2 예행 미통과, 4 이미 열림,
    5 정합성 검사 실패, 6 예행 불일치."""
    p = argparse.ArgumentParser(description="Phase 4 평가 구간 1회 실행 (SDD v1)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true", help="검증 구간 재현 (평가 값을 가린 채)")
    mode.add_argument("--open-eval", action="store_true", help="평가 구간 1회 실행 (잠금 파일 생성)")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--dataset", type=Path, default=DEFAULT_OUT)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--models", type=Path, default=DEFAULT_MODELS_OUT)
    args = p.parse_args(argv)
    return _rehearse(args) if args.rehearse else _open_eval(args)


if __name__ == "__main__":
    sys.exit(main())
