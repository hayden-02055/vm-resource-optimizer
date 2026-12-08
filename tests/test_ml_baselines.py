"""Phase 2 기준선·지표 단위 테스트 T11–T16 (docs/SDD/sdd-phase2-baselines.v1.md §7). 합성 데이터만 쓴다."""
import json

import numpy as np
import pandas as pd
import pytest

from ml.baselines import baseline_predictions, comparison_mask, crosscheck
from ml.metrics import load_group, mae, report, rmse, under_rate


def toy_table() -> pd.DataFrame:
    """VM 1: 학습 3행 + 검증 2행. VM 2: 검증 2행만(B0 없음)."""
    return pd.DataFrame({
        "vm_id": np.array([1, 1, 1, 1, 1, 2, 2], dtype=np.int32),
        "split": pd.Categorical(["train", "train", "train", "val", "val", "val", "val"],
                                categories=["train", "val"]),
        "y": [1.0, 2.0, 6.0, 10.0, 20.0, 3.0, 4.0],
        "cpu_max_6": np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.float32),
        "y_lag_288": np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype=np.float32),
        "y_med7": np.array([9, 8, 7, 6, 5, 4, 3], dtype=np.float32),
        "vm_cpu_mean": np.array([3.0, 3.0, 3.0, 3.0, 3.0, 25.0, 25.0], dtype=np.float32),
    })


# T11
def test_metric_hand_examples():
    y, p = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 5.0])
    assert mae(y, p) == pytest.approx(1.0)
    assert rmse(y, p) == pytest.approx(np.sqrt(5 / 3))
    assert under_rate(y, p) == 0.0
    assert under_rate(np.array([3.0, 3.0]), np.array([1.0, 4.0])) == 0.5
    with pytest.raises(ValueError):
        mae(np.array([1.0, np.nan]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        mae(np.array([1.0]), np.array([1.0, 2.0]))


# T12
def test_b0_uses_train_rows_only():
    df = toy_table()
    b0 = baseline_predictions(df)["B0"]
    assert np.array_equal(b0[:5], np.full(5, 2.0))  # 학습 y [1, 2, 6]의 중앙값
    assert np.isnan(b0[5:]).all()                    # VM 2는 학습 행 없음
    df2 = df.copy()
    df2.loc[df2["split"] == "val", "y"] = 999.0
    assert np.array_equal(baseline_predictions(df2)["B0"], b0, equal_nan=True)


# T13
def test_b1_to_b3_are_phase1_columns():
    df = toy_table()
    preds = baseline_predictions(df)
    for name, col in (("B1", "cpu_max_6"), ("B2", "y_lag_288"), ("B3", "y_med7")):
        assert preds[name].dtype == np.float64
        assert np.array_equal(preds[name], df[col].to_numpy(dtype=np.float64))


# T14
def test_comparison_mask():
    df = toy_table()
    mask = comparison_mask(df, baseline_predictions(df))
    assert mask.tolist() == [False, False, False, True, True, False, False]


# T15
def test_load_group_boundaries():
    got = load_group(np.array([0.0, 0.99, 1.0, 4.99, 5.0, 20.0, 1e6]))
    assert got.tolist() == ["lt1", "lt1", "1to5", "1to5", "5to20", "ge20", "ge20"]
    with pytest.raises(ValueError):
        load_group(np.array([np.nan]))


# T16
def test_report_and_crosscheck(tmp_path):
    rows = pd.DataFrame({"vm_id": [1, 1, 2, 2, 3], "y": [1.0, 2.0, 3.0, 4.0, 5.0],
                         "vm_cpu_mean": [0.5, 0.5, 3.0, 3.0, 30.0]})
    preds = {"B1": np.array([1.0, 3.0, 3.0, 6.0, 6.0]), "M": np.array([1.0, 2.0, 3.0, 5.0, 7.0])}
    overall, by_group, per_vm = report(rows, preds, ref="B1")
    b1 = overall.set_index("model").loc["B1"]
    assert b1["improvement_vs_ref"] == 0.0 and b1["n_rows"] == 5
    assert b1["mae"] == pytest.approx(4 / 5)
    m_per_vm = per_vm[per_vm["model"] == "M"].set_index("vm_id")["mae"]
    assert m_per_vm.tolist() == [0.0, 0.5, 2.0]
    assert overall.set_index("model").loc["M", "vm_median_mae"] == pytest.approx(0.5)
    assert overall.set_index("model").loc["M", "improvement_vs_ref"] == pytest.approx(1 - (3 / 5) / (4 / 5))
    assert by_group["load_group"].unique().tolist() == ["lt1", "1to5", "ge20"]
    assert (by_group.loc[by_group["model"] == "B1", "improvement_vs_ref"] == 0.0).all()
    assert per_vm.columns.tolist() == ["vm_id", "model", "n_rows", "mae"]

    teammate = tmp_path / "validation_precheck.json"
    teammate.write_text(json.dumps({"val_mae": {"B0": 5.0, "B1": 1.0, "B2": 6.0, "B3": 4.0}}))

    def table(b1: float, b3: float = 4.0) -> pd.DataFrame:
        return pd.DataFrame({"model": ["B0", "B1", "B2", "B3"], "mae": [5.0, b1, 6.0, b3]})

    ok = crosscheck(table(1.09), teammate)
    assert ok["pass_b1_close"] and ok["pass_b1_lowest"] and ok["pass"]
    far = crosscheck(table(1.11), teammate)
    assert not far["pass_b1_close"] and not far["pass"]
    not_lowest = crosscheck(table(1.05, b3=1.0), teammate)
    assert not not_lowest["pass_b1_lowest"] and not not_lowest["pass"]
