"""Phase 2 — 기준선 B0~B3와 팀원 수치 대조 (docs/SDD/sdd-phase2-baselines.v1.md).

    python3 src/ml/baselines.py     # 대조 통과 0, 대조 실패 2, 입력 오류 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # 스크립트로 실행할 때 src/를 경로에 넣는다
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.dataset import DEFAULT_OUT, DEFAULT_RESULTS, ROOT, _atomic_write, content_sha256
from ml.metrics import report

TEAMMATE_FILE: Path = ROOT / "results" / "gwa_t12_v11" / "validation_precheck.json"
B1_REL_TOL: float = 0.10
BASELINES: tuple[str, ...] = ("B0", "B1", "B2", "B3")


def baseline_predictions(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """df: Phase 1 테이블 전체(train + val). 반환 배열은 df와 같은 길이, float64.
    B0은 split == "train" 행만으로 VM별 y 중앙값을 계산해 모든 행에 붙인다(학습 행이 없는 VM은 NaN)."""
    train = (df["split"] == "train").to_numpy()
    b0_by_vm = df.loc[train].groupby("vm_id", sort=True)["y"].median()
    return {
        "B0": df["vm_id"].map(b0_by_vm).to_numpy(dtype=np.float64),
        "B1": df["cpu_max_6"].to_numpy(dtype=np.float64),
        "B2": df["y_lag_288"].to_numpy(dtype=np.float64),
        "B3": df["y_med7"].to_numpy(dtype=np.float64),
    }


def comparison_mask(df: pd.DataFrame, preds: dict[str, np.ndarray]) -> np.ndarray:
    """bool 배열. (split == "val") & 모든 preds가 유한."""
    mask = (df["split"] == "val").to_numpy()
    for p in preds.values():
        mask &= np.isfinite(np.asarray(p, dtype=np.float64))
    return mask


def crosscheck(overall: pd.DataFrame, teammate_file: Path = TEAMMATE_FILE) -> dict:
    """SDD 결정 B. 반환 키: b1_ours, b1_teammate, b1_rel_diff, pass_b1_close, pass_b1_lowest, pass,
    teammate_val_mae(B0~B3), ours_val_mae(B0~B3)."""
    teammate = json.loads(Path(teammate_file).read_text(encoding="utf-8"))["val_mae"]
    ours = dict(zip(overall["model"], overall["mae"].astype(float)))
    b1_ours, b1_teammate = ours["B1"], float(teammate["B1"])
    rel = abs(b1_ours - b1_teammate) / b1_teammate
    pass_close = bool(rel <= B1_REL_TOL)
    pass_lowest = bool(b1_ours < min(ours[k] for k in BASELINES if k != "B1"))
    return {
        "b1_ours": b1_ours,
        "b1_teammate": b1_teammate,
        "b1_rel_diff": rel,
        "b1_rel_tol": B1_REL_TOL,
        "pass_b1_close": pass_close,
        "pass_b1_lowest": pass_lowest,
        "pass": pass_close and pass_lowest,
        "teammate_val_mae": {k: float(teammate[k]) for k in BASELINES},
        "ours_val_mae": {k: ours[k] for k in BASELINES},
        "teammate_file": str(Path(teammate_file).relative_to(ROOT)) if Path(teammate_file).is_relative_to(ROOT)
        else str(teammate_file),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI. 대조 통과 0, 대조 실패 2, 입력 오류 1."""
    p = argparse.ArgumentParser(description="Phase 2 기준선과 팀원 수치 대조 (SDD v1)")
    p.add_argument("--dataset", type=Path, default=DEFAULT_OUT)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = p.parse_args(argv)

    try:
        summary = json.loads((args.results_dir / "dataset_summary.json").read_text(encoding="utf-8"))
        df = pd.read_pickle(args.dataset)
    except FileNotFoundError as e:
        print(f"입력 파일이 없다: {e}", file=sys.stderr)
        return 1
    digest = content_sha256(df)
    if digest != summary["content_sha256"]:
        print(f"데이터셋 해시 불일치: {digest} != {summary['content_sha256']}", file=sys.stderr)
        return 1

    preds = baseline_predictions(df)
    mask = comparison_mask(df, preds)
    rows = df.loc[mask, ["vm_id", "y", "vm_cpu_mean"]].reset_index(drop=True)
    overall, by_group, per_vm = report(rows, {k: v[mask] for k, v in preds.items()}, ref="B1")
    cc = crosscheck(overall)
    cc["dataset_content_sha256"] = digest
    cc["n_comparison_rows"] = int(mask.sum())
    cc["n_comparison_vms"] = int(rows["vm_id"].nunique())

    out = args.results_dir
    _atomic_write(out / "baselines_val.csv", lambda f: overall.to_csv(f, index=False))
    _atomic_write(out / "baselines_val_by_load_group.csv", lambda f: by_group.to_csv(f, index=False))
    _atomic_write(out / "baselines_val_per_vm.csv", lambda f: per_vm.to_csv(f, index=False))
    _atomic_write(out / "crosscheck.json",
                  lambda f: f.write_text(json.dumps(cc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"))

    print(overall.to_string(index=False))
    print(json.dumps({k: cc[k] for k in ("b1_ours", "b1_teammate", "b1_rel_diff", "pass_b1_close",
                                         "pass_b1_lowest", "pass", "n_comparison_rows")}, ensure_ascii=False))
    return 0 if cc["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
