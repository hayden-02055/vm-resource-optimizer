"""Phase 1 데이터셋 단위 테스트 T1–T10 (docs/SDD/sdd-phase1-dataset.v1.md §7). 합성 데이터만 쓴다."""
import numpy as np
import pandas as pd
import pytest

from ml.dataset import (
    CAUSAL_FEATURES,
    CUT1,
    CUT2,
    FEATURES,
    VALUE_COLUMNS,
    VM_STAT_FEATURES,
    assign_slots,
    assign_split,
    build_dataset,
    preprocess,
    target_max,
    to_grid,
    vm_rows,
)

T_START = int(CUT1) - 10 * 86400  # 학습 구간 10일 전부터


def regular_ts(n: int, start: int = T_START, step: int = 300) -> np.ndarray:
    return start + step * np.arange(n, dtype=np.int64)


def random_values(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    vals = {"cpu": rng.uniform(0, 50, n)}
    for m in VALUE_COLUMNS[1:]:
        vals[m] = rng.exponential(100.0, n)
    return vals


def raw_frame(vm_id: int, ts: np.ndarray, cores: int = 4, seed: int = 0) -> pd.DataFrame:
    vals = random_values(len(ts), seed)
    return pd.DataFrame({"vm_id": np.int64(vm_id), "ts": ts, "cores": np.int64(cores), **vals})


# T1
def test_assign_slots_rules():
    ts = np.cumsum([1_000_000, 300, 300, 301, 600, 601, 900, 2100]).astype(np.int64)
    slots = assign_slots(ts)
    assert slots.tolist() == [0, 1, 2, 3, 4, 6, 9, 16]
    assert slots[0] == 0 and (np.diff(slots) > 0).all()
    assert assign_slots(regular_ts(5)).tolist() == [0, 1, 2, 3, 4]


def test_to_grid_leaves_empty_slots_nan():
    grid = to_grid(np.array([0, 1, 3]), np.array([1.0, 2.0, 3.0]))
    assert np.array_equal(grid[[0, 1, 3]], [1.0, 2.0, 3.0]) and np.isnan(grid[2])


# T2
def test_target_max_hand_example():
    x = np.array([0, 1, 5, 2, 3, 4, 1, 0, 7, 0], dtype=float)
    y = target_max(x)
    assert y[0] == 5 and y[1] == 5 and y[2] == 7 and y[3] == 7
    assert np.isnan(y[4:]).all()  # 마지막 6칸은 창이 범위를 벗어남
    x2 = x.copy()
    x2[3] = np.nan
    y2 = target_max(x2)
    assert np.isnan(y2[0]) and np.isnan(y2[2]) and y2[3] == 7


# T3
def test_features_do_not_use_future_values():
    n = 3200
    ts = regular_ts(n)
    ts[1500:] += 900  # 공백 하나 포함
    vals = random_values(n, seed=1)
    base = vm_rows(ts, np.full(n, 4), vals)
    rng = np.random.default_rng(7)
    for i in rng.choice(np.arange(2100, n - 10), size=10, replace=False):
        changed = {k: v.copy() for k, v in vals.items()}
        for arr in changed.values():
            arr[i + 1:] = rng.uniform(500, 900, n - i - 1)
        again = vm_rows(ts, np.full(n, 4), changed)
        a = base.loc[i, CAUSAL_FEATURES].to_numpy(dtype=float)
        b = again.loc[i, CAUSAL_FEATURES].to_numpy(dtype=float)
        assert np.array_equal(a, b, equal_nan=True), i
    assert len(CAUSAL_FEATURES) == 34


# T4
def test_assign_split_boundaries():
    ts_t = np.array([CUT1 - 3000, CUT1 - 3000, CUT1, CUT1 - 10, CUT2, CUT1 + 100])
    ts_end = np.array([CUT1 - 1, CUT1, CUT2 - 1, CUT1 + 1790, CUT2 + 1800, np.nan])
    assert assign_split(ts_t, ts_end).tolist() == ["train", "", "val", "", "", ""]


def eval_vm_raw(vm_id: int, seed: int) -> pd.DataFrame:
    start = int(CUT1) - 9 * 86400
    n = int((CUT2 + 86400 - start) // 300)
    return raw_frame(vm_id, regular_ts(n, start=start), seed=seed)


# T5
def test_eval_values_never_affect_output():
    raw = pd.concat([eval_vm_raw(1, 0), eval_vm_raw(2, 1)], ignore_index=True)
    out1, stats1 = build_dataset(raw)
    raw2 = raw.copy()
    later = raw2["ts"] >= CUT2
    raw2.loc[later, list(VALUE_COLUMNS)] = 999.0
    _, stats2 = build_dataset(raw2)
    assert stats1["content_sha256"] == stats2["content_sha256"]
    assert set(out1["split"].astype(str)) == {"train", "val"}
    assert (out1["ts"] < CUT2).all()
    assert out1.columns.tolist() == ["vm_id", "slot", "ts", "ts_end", "split", "y"] + FEATURES


# T6
def test_preprocess_rules():
    ok = raw_frame(1, regular_ts(2100))
    ok = pd.concat([ok.iloc[:1].assign(cores=0, ts=T_START - 300), ok], ignore_index=True)  # 할당 0 선두
    dup = ok.iloc[[10]].assign(cpu=-1.0)
    ok = pd.concat([ok.iloc[:11], dup, ok.iloc[11:]], ignore_index=True)  # 중복 시각, 다른 값
    short_vm = raw_frame(2, regular_ts(1999))
    ts3 = regular_ts(2100)
    ts3[1:] -= np.minimum(np.arange(1, 2100), 50) * 200  # 처음 50개 간격 100초 (2.4%)
    irregular = raw_frame(3, ts3)
    late = raw_frame(4, regular_ts(2100, start=int(CUT1) - 2014 * 300))  # ts < CUT1 인 행 2,015개
    raw = pd.concat([ok, short_vm, irregular, late], ignore_index=True)

    df, excluded, counts = preprocess(raw)
    reasons = dict(zip(excluded["vm_id"], excluded["reason"]))
    assert reasons == {2: "active_rows_lt_2000", 3: "irregular_interval", 4: "train_rows_lt_2016"}
    vm1 = df[df["vm_id"] == 1]
    assert (vm1["cores"] != 0).all() and len(vm1) == 2100
    assert vm1["ts"].is_unique and (vm1["cpu"] >= 0).all()  # 중복 시각은 첫 행 유지
    assert counts["raw"] == len(raw) and counts["after_dedupe"] == len(raw) - 1
    assert counts["after_cores"] == len(raw) - 2

    with pytest.raises(ValueError):
        preprocess(raw.iloc[::-1].reset_index(drop=True))


def gap_vm(gap_slots: int, n: int = 700, at: int = 400):
    """at번째 측정 앞에 gap_slots칸 간격(빈 칸 gap_slots − 1개)을 둔 VM."""
    ts = regular_ts(n)
    ts[at:] += (gap_slots - 1) * 300
    vals = random_values(n, seed=3)
    return ts, vals, vm_rows(ts, np.full(n, 4), vals)


# T7
@pytest.mark.parametrize("gap_slots, w, col, expect_nan", [
    (29, 288, "cpu_mean_288", False),  # 빈 칸 28개 → 관측 260
    (30, 288, "cpu_mean_288", True),   # 빈 칸 29개 → 관측 259
    (4, 36, "cpu_mean_36", False),     # 빈 칸 3개
    (5, 36, "cpu_mean_36", True),      # 빈 칸 4개
])
def test_coverage_rule(gap_slots, w, col, expect_nan):
    ts, vals, rows = gap_vm(gap_slots, n=700, at=400)
    t_idx = 400 + w - gap_slots  # 창이 첫 빈 칸에서 시작하는 행
    slots = assign_slots(ts)
    grid = to_grid(slots, vals["cpu"])
    t = slots[t_idx]
    window = grid[t - w + 1: t + 1]
    assert np.isnan(window).sum() == gap_slots - 1
    got = rows.loc[t_idx, col]
    if expect_nan:
        assert np.isnan(got)
    else:
        assert np.isclose(got, np.nanmean(window))


# T8
def test_seasonal_features():
    n = 2700
    ts = regular_ts(n)
    vals = random_values(n, seed=4)
    rows = vm_rows(ts, np.full(n, 4), vals)
    y = target_max(to_grid(assign_slots(ts), vals["cpu"]))
    t = 2600
    assert rows.loc[t, "y_lag_288"] == y[t - 288]
    assert rows.loc[t, "y_lag_2016"] == y[t - 2016]
    assert rows.loc[t, "y_med7"] == np.median([y[t - 288 * k] for k in range(1, 8)])

    ts2 = ts.copy()
    ts2[2600 - 2016 + 3:] += 600  # 7일 전 창 안에 빈 칸 → y(t−2016) 결측
    rows2 = vm_rows(ts2, np.full(n, 4), vals)
    assert np.isnan(rows2.loc[2600, "y_lag_2016"]) and np.isnan(rows2.loc[2600, "y_med7"])
    assert not np.isnan(rows2.loc[2600, "y_lag_288"])


# T9
def test_vm_stats_use_train_period_only():
    start = int(CUT1) - 8 * 86400
    n = int((CUT1 + 2 * 86400 - start) // 300)
    ts = regular_ts(n, start=start)
    vals = random_values(n, seed=5)
    cores = np.where(ts < CUT1, 4, 8)
    rows = vm_rows(ts, cores, vals)
    changed = {k: v.copy() for k, v in vals.items()}
    changed["cpu"][ts >= CUT1] = 99.0
    rows2 = vm_rows(ts, cores, changed)
    assert rows[VM_STAT_FEATURES].equals(rows2[VM_STAT_FEATURES])
    train_cpu = vals["cpu"][ts < CUT1]
    assert rows.loc[0, "vm_cores"] == 4
    assert np.isclose(rows.loc[0, "vm_cpu_mean"], train_cpu.mean())
    assert np.isclose(rows.loc[0, "vm_cpu_std"], train_cpu.std())
    assert np.isclose(rows.loc[0, "vm_cpu_p99"], np.quantile(train_cpu, 0.99))


# T10
def test_gap_creates_empty_slot_and_drops_recent_rows():
    n = 500
    ts = regular_ts(n)
    ts[300:] += 400  # 300번째 측정 앞 간격 700초 → +2 슬롯, 빈 칸 1개
    rows = vm_rows(ts, np.full(n, 4), random_values(n, seed=6))
    slots = assign_slots(ts)
    assert slots[300] - slots[299] == 2
    lag_cols = [f"cpu_lag_{j}" for j in range(12)]
    has_nan = rows[lag_cols].isna().any(axis=1)
    assert has_nan.iloc[300:311].all()      # 공백 직후 11행
    assert not has_nan.iloc[311]            # 12번째 행부터 다시 정상
