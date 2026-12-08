"""Phase 3 모델 단위 테스트 T17–T23 (docs/SDD/sdd-phase3-models.v1.md §7). 합성 데이터만 쓴다."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import QuantileRegressor

from ml.dataset import FEATURES
from ml.models import (
    HGB_PARAMS,
    LAD_MAX_ITER,
    fit_design,
    fit_lad,
    predict_lad,
    predict_models,
    shuffle_within_vm,
    train_models,
    transform,
)


def toy_phase1(n_train: int = 2400, n_val: int = 600, n_vms: int = 3, seed: int = 0) -> pd.DataFrame:
    """Phase 1 테이블 모양의 합성 데이터. vm_cores는 학습 행에서 상수(→ 선형 설계에서 제외)."""
    rng = np.random.default_rng(seed)
    n = n_train + n_val
    data = {f: rng.normal(size=n).astype(np.float32) for f in FEATURES}
    data["dow"] = rng.integers(0, 7, n).astype(np.float32)
    data["vm_cores"] = np.full(n, 4.0, dtype=np.float32)
    y = 5 + 2 * data["cpu_lag_0"] - data["cpu_max_6"] + rng.standard_t(2, n)
    return pd.DataFrame({
        "vm_id": np.arange(n, dtype=np.int32) % n_vms + 1,
        "slot": np.arange(n, dtype=np.int32),
        "ts": np.arange(n, dtype=np.int64),
        "ts_end": np.arange(n, dtype=np.int64) + 1800,
        "split": pd.Categorical(["train"] * n_train + ["val"] * n_val, categories=["train", "val"]),
        "y": y.astype(np.float64),
        **{f: data[f] for f in FEATURES},
    })


@pytest.fixture(scope="module")
def toy():
    df = toy_phase1()
    return df, train_models(df)


# T17
def test_design_columns_and_scaling():
    df = toy_phase1()
    train = df[df["split"] == "train"]
    d = fit_design(train)
    assert "dow" not in d.columns and "dow_0" not in d.columns
    assert [f"dow_{k}" for k in range(1, 7)] == [c for c in d.columns if c.startswith("dow_")]
    assert d.dropped == ["vm_cores"] and "vm_cores" not in d.columns
    assert len(d.columns) == 43 - 1
    X = transform(d, train)
    assert np.allclose(X.mean(axis=0), 0, atol=1e-9) and np.allclose(X.std(axis=0), 1)

    df2 = df.copy()
    val = df2["split"] == "val"
    df2.loc[val, "cpu_lag_0"] = 1e6
    d2 = fit_design(df2[df2["split"] == "train"])
    assert np.array_equal(d.mean, d2.mean) and np.array_equal(d.std, d2.std)


def heavy_tail_regression(n: int = 2000, p: int = 5, seed: int = 1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = 1.0 + X @ np.arange(1, p + 1) + rng.standard_t(1.5, n)
    return X, y


# T18
def test_lad_matches_exact_lp():
    X, y = heavy_tail_regression()
    _, info = fit_lad(X, y)
    exact = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(X, y)
    exact_obj = float(np.mean(np.abs(y - exact.predict(X))))
    assert info["objective"] <= exact_obj * 1.001


# T19
def test_lad_info():
    X, y = heavy_tail_regression(seed=2)
    coef, info = fit_lad(X, y)
    assert info["iters"] <= LAD_MAX_ITER
    assert len(coef) == X.shape[1] + 1
    assert info["objective"] == pytest.approx(float(np.mean(np.abs(y - predict_lad(coef, X)))), rel=0, abs=1e-12)
    assert isinstance(info["converged"], bool)


# T20
def test_shuffle_within_vm():
    y = np.arange(30, dtype=float)
    vm = np.repeat([3, 1, 2], 10)
    a = shuffle_within_vm(y, vm, seed=42)
    b = shuffle_within_vm(y, vm, seed=42)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, y)
    for v in (1, 2, 3):
        assert np.array_equal(np.sort(a[vm == v]), np.sort(y[vm == v]))


# T21
def test_hgb_params(toy):
    _, models = toy
    params = models["hgb"].get_params()
    assert {k: params[k] for k in HGB_PARAMS} == HGB_PARAMS


# T22
def test_training_uses_train_rows_only(toy):
    df, models = toy
    df2 = df.copy()
    val = (df2["split"] == "val").to_numpy()
    rng = np.random.default_rng(9)
    df2.loc[val, "y"] = rng.uniform(100, 200, val.sum())
    for f in FEATURES:
        df2.loc[val, f] = rng.uniform(-50, 50, val.sum()).astype(np.float32)
    models2 = train_models(df2)
    assert np.array_equal(models["lad_coef"], models2["lad_coef"])
    assert np.array_equal(models["lad_shuf_coef"], models2["lad_shuf_coef"])
    assert np.array_equal(models["ridge"].coef_, models2["ridge"].coef_)
    train = df[~val]
    p1 = models["hgb"].predict(train[FEATURES].to_numpy(dtype=np.float32))
    p2 = models2["hgb"].predict(train[FEATURES].to_numpy(dtype=np.float32))
    assert np.array_equal(p1, p2)


# T23
def test_predict_models_wiring(toy):
    df, models = toy
    preds = predict_models(models, df)
    assert list(preds) == ["LAD", "Ridge", "HGB", "LAD_shuf"]
    for p in preds.values():
        assert p.dtype == np.float64 and len(p) == len(df) and np.isfinite(p).all()
