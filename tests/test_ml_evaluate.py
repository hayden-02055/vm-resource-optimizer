"""Phase 4 평가 단위 테스트 T24–T29 (docs/SDD/sdd-phase4-evaluate.v1.md §7). 합성 데이터와 임시 디렉터리만 쓴다."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.dataset import (
    CUT1,
    CUT2,
    FEATURES,
    VALUE_COLUMNS,
    assign_split,
    content_sha256,
    file_sha256,
    preprocess,
)
from ml.evaluate import (
    LOCK_NAME,
    build_rows,
    load_models,
    main,
    select_split,
    unmasked_frame,
)


def synthetic_raw(n_vms: int = 2, seed: int = 0) -> pd.DataFrame:
    """학습 9일 + 검증 + 평가 1일. 활성 행·학습 행 하한을 넘는 VM들."""
    rng = np.random.default_rng(seed)
    start = int(CUT1) - 9 * 86400
    n = int((CUT2 + 86400 - start) // 300)
    frames = []
    for vm in range(1, n_vms + 1):
        ts = start + 300 * np.arange(n, dtype=np.int64)
        vals = {"cpu": rng.uniform(0, 50, n)}
        for m in VALUE_COLUMNS[1:]:
            vals[m] = rng.exponential(100.0, n)
        frames.append(pd.DataFrame({"vm_id": np.int64(vm), "ts": ts, "cores": np.int64(4), **vals}))
    return pd.concat(frames, ignore_index=True)


# T24
def test_unmasked_frame_keeps_eval_values():
    raw = synthetic_raw()
    masked, _, _ = preprocess(raw)
    un = unmasked_frame(raw, masked)
    late = un["ts"].to_numpy() >= CUT2
    assert late.any()
    assert masked.loc[late, "cpu"].isna().all()
    assert np.array_equal(un.loc[late, "cpu"].to_numpy(), raw.loc[raw["ts"] >= CUT2, "cpu"].to_numpy())
    for c in ("vm_id", "ts", "cores"):
        assert np.array_equal(un[c].to_numpy(), masked[c].to_numpy())
    with pytest.raises(ValueError):
        unmasked_frame(raw, masked.iloc[1:].reset_index(drop=True))


# T25
def test_select_split_rules():
    raw = synthetic_raw()
    masked, _, _ = preprocess(raw)
    rows = build_rows(unmasked_frame(raw, masked))
    ev = select_split(rows, "eval")
    assert len(ev) > 0 and (ev["ts"] >= CUT2).all() and set(ev["split"].astype(str)) == {"eval"}
    for which in ("train", "val"):
        part = select_split(rows, which)
        expect = rows.loc[(assign_split(rows["ts"].to_numpy(), rows["ts_end"].to_numpy()) == which)
                          & rows[["y"] + FEATURES].notna().all(axis=1).to_numpy()]
        assert len(part) == len(expect) > 0
        assert np.array_equal(part["ts"].to_numpy(), expect["ts"].to_numpy())
    for part in (ev, select_split(rows, "train")):
        assert not part[["y"] + FEATURES].isna().any().any()


# T26
def test_train_val_rows_ignore_eval_values():
    raw = synthetic_raw()
    raw2 = raw.copy()
    raw2.loc[raw2["ts"] >= CUT2, list(VALUE_COLUMNS)] = 777.0
    hashes = []
    for r in (raw, raw2):
        masked, _, _ = preprocess(r)
        rows = build_rows(unmasked_frame(r, masked))
        hashes.append((content_sha256(select_split(rows, "train")), content_sha256(select_split(rows, "val"))))
    assert hashes[0] == hashes[1]


# T27
def test_load_models_checks_sha(tmp_path):
    path = tmp_path / "m.joblib"
    joblib.dump({"design": None, "lad_coef": np.arange(3.0)}, path)
    with pytest.raises(ValueError):
        load_models(path, "0" * 64)
    assert np.array_equal(load_models(path, file_sha256(path))["lad_coef"], np.arange(3.0))


def missing_args(tmp_path):
    return ["--results-dir", str(tmp_path), "--input", str(tmp_path / "none.csv"),
            "--dataset", str(tmp_path / "none.pkl"), "--models", str(tmp_path / "none.joblib")]


# T28
def test_open_eval_refuses_when_locked(tmp_path):
    (tmp_path / LOCK_NAME).write_text("{}")
    (tmp_path / "rehearsal_summary.json").write_text(json.dumps({"pass": True}))
    assert main(["--open-eval"] + missing_args(tmp_path)) == 4


# T29
def test_open_eval_requires_rehearsal(tmp_path):
    assert main(["--open-eval"] + missing_args(tmp_path)) == 2
    assert not (tmp_path / LOCK_NAME).exists()
    (tmp_path / "rehearsal_summary.json").write_text(json.dumps({"pass": False}))
    assert main(["--open-eval"] + missing_args(tmp_path)) == 2
    assert not (tmp_path / LOCK_NAME).exists()


# T30 (회귀 테스트): models.py를 스크립트로 실행해 저장한 모델 파일은 `__main__.LinearDesign`을 참조한다
def test_load_models_resolves_main_module_class(tmp_path, monkeypatch):
    import sys

    from ml.models import LinearDesign

    main_mod = sys.modules["__main__"]
    monkeypatch.setattr(LinearDesign, "__module__", "__main__")
    monkeypatch.setattr(main_mod, "LinearDesign", LinearDesign, raising=False)
    design = LinearDesign(columns=["a"], mean=np.zeros(1), std=np.ones(1), dropped=[])
    path = tmp_path / "m.joblib"
    joblib.dump({"design": design}, path)
    assert b"__main__" in path.read_bytes()
    monkeypatch.delattr(main_mod, "LinearDesign")  # 다른 스크립트에서 읽는 상황
    loaded = load_models(path, file_sha256(path))
    assert isinstance(loaded["design"], LinearDesign) and loaded["design"].columns == ["a"]
