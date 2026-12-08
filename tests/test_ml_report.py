"""Phase 6a 보고서 재료 단위 테스트 T31–T39 (docs/SDD/sdd-phase6-report-assets.v1.md §7).
합성 데이터와 임시 디렉터리만 쓴다."""
import numpy as np
import pandas as pd
import pytest

from ml.dataset import FEATURES
from ml.report import (
    FEATURE_GROUPS,
    bootstrap_ci,
    hourly_pattern,
    main,
    md_table,
    per_vm_matrix,
    permutation_importance_groups,
    weighted_mae,
)


def per_vm_frame(rows: list[tuple[int, str, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["vm_id", "model", "n_rows", "mae"])


def random_per_vm(n_vm: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for vm in range(1, n_vm + 1):
        n = int(rng.integers(10, 100))
        ref = float(rng.uniform(1, 5))
        rows += [(vm, "B1", n, ref), (vm, "M", n, ref * float(rng.uniform(0.5, 1.2)))]
    return per_vm_frame(rows)


def test_t31_per_vm_matrix_and_weighted_mae():
    pv = per_vm_frame([(1, "A", 1, 1.0), (2, "A", 3, 3.0)])
    vm_ids, w, m = per_vm_matrix(pv, order=("A",))
    assert vm_ids.tolist() == [1, 2]
    assert w.tolist() == [1.0, 3.0]
    assert m.tolist() == [[1.0], [3.0]]
    assert weighted_mae(pv, order=("A",))["A"] == pytest.approx(2.5)

    missing = per_vm_frame([(1, "A", 1, 1.0), (1, "B", 1, 1.0), (2, "A", 3, 3.0)])
    with pytest.raises(ValueError):
        per_vm_matrix(missing, order=("A", "B"))
    uneven = per_vm_frame([(1, "A", 1, 1.0), (1, "B", 2, 1.0)])
    with pytest.raises(ValueError):
        per_vm_matrix(uneven, order=("A", "B"))


def test_t32_bootstrap_identical_model_and_ref():
    pv = random_per_vm()
    same = pd.concat([pv[pv.model == "B1"], pv[pv.model == "B1"].assign(model="M")])
    out = bootstrap_ci(same, ref="B1", b=200, seed=1, order=("B1", "M")).iloc[0]
    assert out["model"] == "M"
    assert out["improvement_vs_ref"] == 0.0
    assert (out["ci_low"], out["ci_high"]) == (0.0, 0.0)
    assert out["vm_win_rate"] == 0.0
    assert out["vm_tie_rate"] == 1.0


def test_t33_bootstrap_deterministic_paired_point():
    pv = random_per_vm()
    a = bootstrap_ci(pv, ref="B1", b=300, seed=7, order=("B1", "M"))
    b = bootstrap_ci(pv, ref="B1", b=300, seed=7, order=("B1", "M"))
    pd.testing.assert_frame_equal(a, b)
    c = bootstrap_ci(pv, ref="B1", b=300, seed=8, order=("B1", "M"))
    assert (a["ci_low"].iloc[0], a["ci_high"].iloc[0]) != (c["ci_low"].iloc[0], c["ci_high"].iloc[0])

    # 손 계산: B1 = (1·2 + 3·4) / 4 = 3.5, M = (1·1 + 3·2) / 4 = 1.75 → 개선율 0.5
    small = per_vm_frame([(1, "B1", 1, 2.0), (1, "M", 1, 1.0), (2, "B1", 3, 4.0), (2, "M", 3, 2.0)])
    row = bootstrap_ci(small, ref="B1", b=50, seed=0, order=("B1", "M")).iloc[0]
    assert row["mae"] == pytest.approx(1.75)
    assert row["improvement_vs_ref"] == pytest.approx(0.5)
    assert row["ci_low"] <= row["improvement_vs_ref"] <= row["ci_high"]


def test_t34_bootstrap_win_and_tie_rates():
    pv = per_vm_frame([
        (1, "B1", 10, 2.0), (1, "M", 10, 1.0),   # 모델이 작음 → 승
        (2, "B1", 10, 2.0), (2, "M", 10, 2.0),   # 같음 → 동률
        (3, "B1", 10, 2.0), (3, "M", 10, 3.0),   # 모델이 큼 → 패
    ])
    row = bootstrap_ci(pv, ref="B1", b=50, seed=0, order=("B1", "M")).iloc[0]
    assert row["vm_win_rate"] == pytest.approx(1 / 3)
    assert row["vm_tie_rate"] == pytest.approx(1 / 3)


def test_t35_hourly_pattern_train_only_utc_hour():
    df = pd.DataFrame({
        "split": ["train", "train", "val"],
        "ts": [5 * 3600 + 10, 5 * 3600 + 20, 5 * 3600 + 30],
        "dow": [2.0, 6.0, 2.0],
        "y": [1.0, 3.0, 100.0],
    })
    out = hourly_pattern(df)
    assert out["hour"].tolist() == list(range(24))
    assert out.loc[5, "weekday_mean_y"] == 1.0
    assert out.loc[5, "weekend_mean_y"] == 3.0
    assert out.drop(index=5)[["weekday_mean_y", "weekend_mean_y"]].isna().all().all()
    changed = df.copy()
    changed.loc[2, "y"] = 999.0
    pd.testing.assert_frame_equal(hourly_pattern(changed), out)


def test_t36_feature_groups_cover_features_once():
    flat = [c for cols in FEATURE_GROUPS.values() for c in cols]
    assert len(FEATURE_GROUPS) == 8
    assert len(flat) == len(set(flat))
    assert set(flat) == set(FEATURES)


def test_t37_permutation_importance_groups():
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame({c: np.zeros(n) for c in FEATURES})
    df["cpu_lag_0"] = rng.normal(size=n)
    df["y"] = 2 * df["cpu_lag_0"]

    def predict_fn(d: pd.DataFrame) -> dict[str, np.ndarray]:
        return {"M": 2 * d["cpu_lag_0"].to_numpy()}

    out = permutation_importance_groups(df, predict_fn, n_sample=200, repeats=2, seed=3)
    assert out["group"].tolist() == list(FEATURE_GROUPS)
    assert (out["base_mae"] == 0.0).all()
    imp = out.set_index("group")["delta_mae_mean"]
    assert imp["cpu_recent"] > 0
    assert (imp.drop("cpu_recent") == 0.0).all()
    assert (out["n_rows"] == 200).all()
    pd.testing.assert_frame_equal(
        out, permutation_importance_groups(df, predict_fn, n_sample=200, repeats=2, seed=3))
    every = permutation_importance_groups(df, predict_fn, n_sample=10_000, repeats=1, seed=3)
    assert (every["n_rows"] == n).all()


def test_t38_main_without_lock_returns_2(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    out = tmp_path / "out"
    code = main(["--results-dir", str(results), "--out-dir", str(out),
                 "--dataset", str(tmp_path / "none.pkl"), "--models", str(tmp_path / "none.joblib")])
    assert code == 2
    assert not out.exists()


def test_t39_md_table_exact():
    assert md_table(pd.DataFrame({"a": ["1"], "b": ["x"]})) == "| a | b |\n|---|---|\n| 1 | x |\n"
