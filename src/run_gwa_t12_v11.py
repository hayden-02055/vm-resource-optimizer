"""GWA-T-12 ML 적합성 공식 실행 (계획서 v1.1).

실행 (ml_confo_verifi 폴더):
  .venv/bin/python -m src.run_gwa_t12_v11 --phase freeze      # 동결본 체크섬 기록
  .venv/bin/python -m src.run_gwa_t12_v11 --phase validation  # 학습·검증, 사전 점검, 모델 저장
  .venv/bin/python -m src.run_gwa_t12_v11 --phase rehearse    # 평가 코드를 검증 구간으로 예행 실행
  .venv/bin/python -m src.run_gwa_t12_v11 --phase evaluate    # 평가 구간 1회 실행 (잠금 파일로 재실행 차단)

freeze·validation·rehearse는 평가 구간 CPU·디스크 값을 CSV 파싱 직후 버리고 어떤 계산에도 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import solve
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor

from .config import DAY, H, ROOT, SEED, STEP_SEC
from .diagnose_gwa_t12 import anchored_grid, fit_spec, predict
from .validate_gwa_t12 import (CLEAN_CSV, CLEAN_SHA, DYNAMIC, FEATURES, GROUPS, IDX, MIN_TRAIN_SLOTS, OUT_DATA, RECORD,
                               RULES, Record, bootstrap, full_window, group_bounds, lag, per_vm_mae, read_index,
                               read_pre_cut2, ridge_design, rolling, score, sha256, split_masks, target, vm_statistics)

PLAN = ROOT / "data" / "GWA_T12_ML적합성_검증계획_v1.1.md"
OUT = ROOT / "results" / "gwa_t12_v11"
FREEZE = OUT / "plan_freeze.json"
PRECHECK = OUT / "validation_precheck.json"
MODELS = OUT / "models.joblib"
LOCK = OUT / "EVALUATION_OPENED.lock"

MIN_OBS = 0.90
RIDGE_ALPHA = 0.1
IRLS_MAX, IRLS_TOL, IRLS_DELTA = 40, 1e-5, 1e-4
SHUFFLE_MARGIN = 0.95
FULL_COVERAGE = 0.90  # 측정 유무로 본 유효 행 비율 분포가 0.85~0.93에서 비어 있어 이 값으로 나눈다
N_INVARIANCE_VMS = 100


def need_obs(w: int) -> int:
    return int(np.ceil(w * MIN_OBS - 1e-9))


def rolling_obs(a: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """창의 90% 이상이 관측되면 관측값만으로 최대·평균을 계산한다."""
    mx, mn = np.full(len(a), np.nan), np.full(len(a), np.nan)
    if len(a) < w:
        return mx, mn
    obs = ~np.isnan(a)
    cn = np.concatenate([[0], np.cumsum(obs)])
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(a))])
    cnt, total = cn[w:] - cn[:-w], cs[w:] - cs[:-w]
    ok = cnt >= need_obs(w)
    m = np.fmax.reduce(sliding_window_view(a, w), axis=1)
    mx[w - 1:] = np.where(ok, m, np.nan)
    mean = np.full(len(cnt), np.nan)
    mean[ok] = total[ok] / cnt[ok]
    mn[w - 1:] = mean
    return mx, mn


def features_v11(x: np.ndarray, disk: np.ndarray, real_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = target(x)
    seasonal = np.vstack([lag(y, DAY * k) for k in range(1, 8)])
    med7 = np.median(seasonal, axis=0)
    ts = np.where(real_ts >= 0, real_ts.astype(float), np.nan)
    phase = 2 * np.pi * (np.mod(ts, 86400) / 86400)
    dow = np.mod(np.floor(ts / 86400) + 3, 7)
    max36, mean36 = rolling_obs(x, 36)
    max288, mean288 = rolling_obs(x, DAY)
    cols = [lag(x, k) for k in range(12)] + [rolling(x, 6, np.max), max36, max288, mean36, mean288]
    cols += [seasonal[0], seasonal[1], seasonal[6], med7]
    cols += [disk.copy(), rolling(disk, 6, np.mean), np.sin(phase), np.cos(phase)]
    cols += [np.where(np.isnan(dow), np.nan, (dow == k).astype(float)) for k in range(7)]
    F = np.empty((len(x), len(DYNAMIC)))
    for j, c in enumerate(cols):
        F[:, j] = c
    return F, y


def min_count(p: np.ndarray, w: int, need: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(p)])
    o = np.zeros(len(p), bool)
    if len(p) >= w:
        o[w - 1:] = (c[w:] - c[:-w]) >= need
    return o


def mask_v11(p: np.ndarray) -> np.ndarray:
    """§1.2 규칙을 측정 유무만으로 적용한다."""
    N = len(p)
    fut = np.zeros(N, bool)
    if N > H:
        fut[:-H] = full_window(p, H)[H:]
    ok = p & full_window(p, 12) & fut & min_count(p, 36, need_obs(36)) & min_count(p, DAY, need_obs(DAY))
    for k in range(1, 8):
        s = np.zeros(N, bool)
        if N > DAY * k:
            s[DAY * k:] = fut[:-DAY * k]
        ok &= s
    return ok


def fit_lad(X: np.ndarray, y: np.ndarray, chunk: int = 500_000) -> dict:
    """규제 없는 LAD. 요일 원-핫의 기준 범주(dow_0)와 상수 열을 빼서 절편과의 공선을 없애고 IRLS로 푼다."""
    Z0 = ridge_design(X)
    mu, sd = Z0.mean(0), Z0.std(0)
    keep = sd > 0
    keep[IDX["dow_0"]] = False
    Z = (Z0[:, keep] - mu[keep]) / sd[keep]
    del Z0
    b0 = float(y.mean())
    coef = solve(Z.T @ Z, Z.T @ (y - b0), assume_a="pos")
    res = y - (Z @ coef + b0)
    best_obj, best, stall, it, converged = float(np.abs(res).mean()), (b0, coef), 0, 0, False
    p = Z.shape[1]
    for it in range(1, IRLS_MAX + 1):
        w = 1.0 / np.maximum(np.abs(res), IRLS_DELTA)
        w /= w.mean()
        A, b = np.zeros((p + 1, p + 1)), np.zeros(p + 1)
        for i in range(0, len(y), chunk):
            C = np.c_[np.ones(len(y[i:i + chunk])), Z[i:i + chunk]]
            CW = C * w[i:i + chunk, None]
            A += CW.T @ C
            b += CW.T @ y[i:i + chunk]
        sol = solve(A, b, assume_a="pos")
        b0, coef = float(sol[0]), sol[1:]
        res = y - (Z @ coef + b0)
        obj = float(np.abs(res).mean())
        improved = (best_obj - obj) / max(best_obj, 1e-12)
        if obj < best_obj:
            best_obj, best = obj, (b0, coef)
        stall = stall + 1 if improved < IRLS_TOL else 0
        if stall >= 2:
            converged = True
            break
    return {"mu": mu, "sd": sd, "keep": keep, "b0": best[0], "coef": best[1], "iters": it, "objective": best_obj,
            "converged": converged}


def predict_lad(m: dict, X: np.ndarray) -> np.ndarray:
    Z = (ridge_design(X)[:, m["keep"]] - m["mu"][m["keep"]]) / m["sd"][m["keep"]]
    return Z @ m["coef"] + m["b0"]


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def self_test() -> list[str]:
    rng = np.random.default_rng(SEED)
    N = 3200
    x, disk = rng.uniform(0, 100, N), rng.uniform(0, 50, N)
    ts = 1_376_000_000 + STEP_SEC * np.arange(N)
    x[2500] = np.nan
    disk[2500] = np.nan
    F, y = features_v11(x, disk, ts)
    t = 2600
    w = x[t - 287:t + 1]
    assert np.isclose(F[t, IDX["max_288"]], np.nanmax(w)) and np.isclose(F[t, IDX["mean_288"]], np.nanmean(w))
    valid = ~np.isnan(F).any(1) & ~np.isnan(y)
    assert np.array_equal(valid, mask_v11(~np.isnan(x)))
    assert valid[t]
    x2 = x.copy()
    x2[2490:2500] = np.nan  # 36슬롯 창 결측 11개 > 허용 3개
    F2, _ = features_v11(x2, disk, ts)
    assert np.isnan(F2[2510, IDX["max_36"]]) and not np.isnan(F2[2510, IDX["max_288"]])
    for t_ in rng.integers(2100, N - 10, 30):
        a, b = x.copy(), disk.copy()
        a[t_ + 1:] += rng.uniform(1, 50, N - t_ - 1)
        b[t_ + 1:] += rng.uniform(1, 50, N - t_ - 1)
        Fp, _ = features_v11(a, b, ts)
        assert np.array_equal(F[t_], Fp[t_], equal_nan=True)
    notes = ["90% 관측 규칙, 값·측정 마스크 일치, 미래 불변"]

    n, p = 3000, len(FEATURES)
    X = rng.uniform(0, 10, (n, p))
    dow = rng.integers(0, 7, n)
    for k in range(7):
        X[:, IDX[f"dow_{k}"]] = (dow == k).astype(float)
    beta = rng.normal(size=p)
    yy = X @ beta + rng.laplace(scale=1.0, size=n)
    m = fit_lad(X, yy)
    Z = (ridge_design(X)[:, m["keep"]] - m["mu"][m["keep"]]) / m["sd"][m["keep"]]
    exact = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(Z, yy)
    exact_obj = mae(exact.predict(Z), yy)
    assert m["objective"] <= exact_obj * 1.001, f"IRLS {m['objective']} vs LP {exact_obj}"
    notes.append(f"LAD IRLS 목적함수가 선형계획 정확해와 일치 ({m['objective']:.5f} vs {exact_obj:.5f})")
    return notes


def check_freeze() -> dict:
    fz = json.loads(FREEZE.read_text(encoding="utf-8"))
    text = PLAN.read_text(encoding="utf-8")
    sec7 = re.search(r"^## 7\..*?(?=^## 8\.)", text, flags=re.S | re.M).group(0)
    assert sha256(PLAN) == fz["plan_sha256"], "동결본 v1.1이 바뀜"
    assert hashlib.sha256(sec7.encode("utf-8")).hexdigest() == fz["section7_sha256"], "§7이 바뀜"
    assert sha256(CLEAN_CSV) == CLEAN_SHA, "정제 CSV가 바뀜"
    return fz


def phase_freeze(rec: Record) -> None:
    text = PLAN.read_text(encoding="utf-8")
    sec7 = re.search(r"^## 7\..*?(?=^## 8\.)", text, flags=re.S | re.M).group(0)
    new = {"plan_file": PLAN.name, "plan_sha256": sha256(PLAN),
           "section7_sha256": hashlib.sha256(sec7.encode("utf-8")).hexdigest()}
    if FREEZE.exists():
        old = json.loads(FREEZE.read_text(encoding="utf-8"))
        assert all(old[k] == v for k, v in new.items()), "이미 다른 내용으로 동결됨. v1.2로 올려야 한다"
        rec.log("동결 체크섬이 이미 같음")
        return
    new["frozen_at"] = dt.datetime.now().isoformat(timespec="seconds")
    FREEZE.write_text(json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8")
    rec.log(f"v1.1 동결: 문서 `{new['plan_sha256'][:12]}…`, §7 `{new['section7_sha256'][:12]}…`")


def prepare(rec: Record) -> dict:
    v_idx, t_idx, kept = read_index(rec)
    T0, T1 = int(t_idx.min()), int(t_idx.max())
    cut1, cut2 = T0 + 0.70 * (T1 - T0), T0 + 0.85 * (T1 - T0)
    v1 = json.loads((OUT_DATA / "split_info.json").read_text(encoding="utf-8"))
    assert (T0, T1, cut1, cut2) == (v1["T0"], v1["T1"], v1["cut1"], v1["cut2"])
    eval_slots = int(np.floor((T1 - cut2) / STEP_SEC)) - H + 1
    grids, rows, n_drop, n_empty, align, day_rows = {}, [], 0, 0, [], []
    for s, e in zip(*group_bounds(v_idx)):
        vm, ts = int(v_idx[s]), t_idx[s:e]
        sl, kp = anchored_grid(ts)
        R = np.full(int(sl[kp][-1]) + 1, -1, np.int64)
        R[sl[kp]] = ts[kp]
        P = R >= 0
        n_drop += int((~kp).sum())
        n_empty += int((~P).sum())
        align.append(np.abs(ts[kp] - (ts[0] + STEP_SEC * sl[kp])))
        tr, va, ev, _ = split_masks(R, cut1, cut2)
        ok = mask_v11(P)
        n_slots = int((P & (R < cut1)).sum())
        reason = "" if n_slots >= MIN_TRAIN_SLOTS else "학습 활성 슬롯 부족"
        if not reason and not (ok & ev).any():
            reason = "유효한 평가 행 없음"
        rows.append({"vm_id": vm, "n_slots": len(R), "n_train_active": n_slots, "n_train_rows": int((ok & tr).sum()),
                     "n_val_rows": int((ok & va).sum()), "n_eval_rows": int((ok & ev).sum()),
                     "eval_coverage": int((ok & ev).sum()) / eval_slots, "excluded": bool(reason), "reason": reason})
        if not reason:
            grids[vm] = R
            for seg, m in (("val", ok & va), ("eval", ok & ev)):
                day_rows.append(pd.DataFrame({"segment": seg, "vm": vm, "day": R[m] // 86400}))
    tab = pd.DataFrame(rows)
    tv = tab[~tab.excluded].reset_index(drop=True)
    days = pd.concat(day_rows)
    daily = days.groupby(["segment", "day"]).agg(vm_count=("vm", "nunique"), rows=("vm", "size")).reset_index()
    daily["date_utc"] = pd.to_datetime(daily.day * 86400, unit="s").dt.strftime("%Y-%m-%d")
    a = np.concatenate(align)
    info = {"T0": T0, "T1": T1, "cut1": cut1, "cut2": cut2, "eval_slots": eval_slots, "n_vm_input": len(kept),
            "n_vm_target": len(tv), "n_empty_slots": n_empty, "n_dropped_rows": n_drop,
            "align_sec": {"median": float(np.median(a)), "p99": float(np.percentile(a, 99)), "max": float(a.max())},
            "excluded": tab[tab.excluded].reason.value_counts().to_dict(),
            "rows": {k: int(tv[f"n_{k}_rows"].sum()) for k in ("train", "val", "eval")},
            "median_train_rows_per_vm": float(tv.n_train_rows.median())}
    return {"kept": kept, "grids": grids, "tab": tab, "tv": tv, "daily": daily, "info": info, "cut1": cut1, "cut2": cut2}


def assemble(d: pd.DataFrame, ctx: dict, segs: tuple[str, ...], sample: set | None = None) -> dict:
    tv, grids, cut1, cut2 = ctx["tv"], ctx["grids"], ctx["cut1"], ctx["cut2"]
    vms = tv.vm_id.to_numpy()
    n = {k: int(tv[f"n_{k}_rows"].sum()) for k in segs}
    p = len(FEATURES)
    out = {k: {"X": np.empty((n[k], p)), "y": np.empty(n[k]), "v": np.empty(n[k], np.int32),
               "start": np.empty(n[k], np.int64), "end": np.empty(n[k], np.int64)} for k in segs}
    pos = {k: 0 for k in segs}
    b0, stats, series = np.empty(len(vms)), np.empty((len(vms), 4)), {}
    dv, dts, dc, dcpu, dd = (d[c].to_numpy() for c in ("vm", "ts", "cores", "cpu", "disk"))
    bounds = {int(dv[s]): (s, e) for s, e in zip(*group_bounds(dv))}
    for j, vm in enumerate(vms.tolist()):
        R = grids[vm]
        s, e = bounds[vm]
        slots, known = np.flatnonzero(R >= 0), R[R >= 0]
        q = np.minimum(np.searchsorted(known, dts[s:e]), len(known) - 1)
        hit = known[q] == dts[s:e]
        sl = slots[q[hit]]
        x, disk, cores = np.full(len(R), np.nan), np.full(len(R), np.nan), np.full(len(R), np.nan)
        x[sl], disk[sl], cores[sl] = dcpu[s:e][hit], dd[s:e][hit], dc[s:e][hit]
        F, y = features_v11(x, disk, R)
        st = vm_statistics(x, R, cores, cut1)
        tr, va, ev, end = split_masks(R, cut1, cut2)
        seg_mask = {"train": tr, "val": va, "eval": ev}
        ok = mask_v11(R >= 0)
        vals = ~np.isnan(F).any(1) & ~np.isnan(y)
        for k in segs:
            assert np.array_equal(vals & seg_mask[k], ok & seg_mask[k]), f"VM {vm} {k}: 값·측정 마스크 불일치"
        stats[j], b0[j] = st, np.median(y[tr & ~np.isnan(y)])
        for k in segs:
            idx = np.flatnonzero(ok & seg_mask[k])
            i, m = pos[k], len(idx)
            o = out[k]
            o["X"][i:i + m, :len(DYNAMIC)], o["X"][i:i + m, len(DYNAMIC):] = F[idx], st
            o["y"][i:i + m], o["v"][i:i + m], o["start"][i:i + m], o["end"][i:i + m] = y[idx], j, R[idx], end[idx]
            pos[k] = i + m
        if sample and vm in sample:
            series[vm] = (x, disk, cores, R)
    for k in segs:
        assert pos[k] == n[k], f"{k} 행 수 불일치"
    return {"segments": out, "b0": b0, "stats": stats, "series": series, "vms": vms}


def invariance(series: dict, cut1: float, cut2: float, segs: tuple[str, ...], rng) -> dict:
    count = {k: 0 for k in segs}
    for vm, (x, disk, cores, R) in series.items():
        F, _ = features_v11(x, disk, R)
        st = vm_statistics(x, R, cores, cut1)
        tr, va, ev, _ = split_masks(R, cut1, cut2)
        ok = mask_v11(R >= 0)
        seg_mask = {"train": tr, "val": va, "eval": ev}
        for k in segs:
            ids = np.flatnonzero(ok & seg_mask[k])
            for t in rng.choice(ids, size=min(5, len(ids)), replace=False) if len(ids) else []:
                a, b = x.copy(), disk.copy()
                a[t + 1:] += rng.uniform(1, 50, len(x) - t - 1)
                b[t + 1:] += rng.uniform(1, 50, len(x) - t - 1)
                F2, _ = features_v11(a, b, R)
                assert np.array_equal(F[t], F2[t], equal_nan=True), f"VM {vm} t={t}: 미래 값에 반응"
                if k != "train":
                    assert np.array_equal(st, vm_statistics(a, R, cores, cut1)), "VM 통계가 미래 값에 반응"
                count[k] += 1
    return count


def base_preds(seg: dict, b0: np.ndarray) -> dict:
    X = seg["X"]
    return {"B0": b0[seg["v"]], "B1": X[:, IDX["max_6"]].copy(), "B2": X[:, IDX["y_lag288"]].copy(),
            "B3": X[:, IDX["y_med7"]].copy()}


def all_preds(seg: dict, b0: np.ndarray, pick: np.ndarray, models: dict) -> dict:
    p = base_preds(seg, b0)
    p["B*"] = np.choose(pick[seg["v"]], [p[r] for r in RULES])
    p["M1"] = predict_lad(models["M1"], seg["X"])
    p["Ridge"] = predict(models["Ridge"], seg["X"])
    p["HGB"] = models["HGB"].predict(seg["X"])
    return p


def report(rec: Record, name: str, prefix: str, seg: dict, preds: dict, stats: np.ndarray, vms: np.ndarray,
           full_set: np.ndarray, rng) -> dict:
    y, v = seg["y"], seg["v"]
    nvm = len(vms)
    overall = score(y, preds, v, nvm)
    overall.to_csv(OUT / f"{prefix}metrics.csv", index=False)
    rec.write(f"\n**전체 ({name})**")
    rec.table(overall[["모델", "MAE", "개선율_vs_B1", "개선율_vs_Bstar", "VM별MAE_중앙값", "승률_vs_B1", "승률_vs_Bstar"]])
    rec.write("**할당 위험 지표 (판정 미사용)**")
    rec.table(overall[["모델", "과소예측비율", "급증구간MAE", "RMSE"]])
    m = stats[:, 1]
    grp = np.select([m < 1, m < 5, m <= 20], [0, 1, 2], default=3)
    frames = []
    for g, label in enumerate(GROUPS):
        idx = np.flatnonzero(grp[v] == g)
        if len(idx):
            f = score(y, preds, v, nvm, idx)
            f.insert(0, "부하그룹", label)
            f.insert(1, "VM수", int(len(np.unique(v[idx]))))
            f.insert(2, "행수", len(idx))
            frames.append(f)
    by_group = pd.concat(frames, ignore_index=True)
    by_group.to_csv(OUT / f"{prefix}metrics_by_load_group.csv", index=False)
    rec.write("**부하 그룹별 M1**")
    rec.table(by_group[by_group.모델 == "M1"][["부하그룹", "VM수", "행수", "MAE", "개선율_vs_B1", "개선율_vs_Bstar", "승률_vs_B1", "승률_vs_Bstar", "과소예측비율"]])
    frames = []
    for label, mask in (("평가 구간 내내 관측", full_set), ("중간에 빠짐", ~full_set)):
        idx = np.flatnonzero(mask[v])
        if len(idx):
            f = score(y, preds, v, nvm, idx)
            f.insert(0, "VM 집합", label)
            f.insert(1, "VM수", int(len(np.unique(v[idx]))))
            f.insert(2, "행수", len(idx))
            frames.append(f)
    by_set = pd.concat(frames, ignore_index=True)
    by_set.to_csv(OUT / f"{prefix}metrics_by_vm_set.csv", index=False)
    rec.write("**VM 집합별 M1**")
    rec.table(by_set[by_set.모델 == "M1"][["VM 집합", "VM수", "행수", "MAE", "개선율_vs_B1", "개선율_vs_Bstar", "승률_vs_Bstar"]])
    per_vm = pd.DataFrame({"vm_id": vms, "load_group": np.array(GROUPS)[grp], "train_mean_cpu": m,
                           "full_coverage": full_set, "n_rows": np.bincount(v, minlength=nvm)})
    for k, p in preds.items():
        per_vm[f"mae_{k}"] = per_vm_mae(np.abs(p - y), v, nvm)
    per_vm.to_csv(OUT / f"{prefix}per_vm.csv", index=False)
    pairs = (("M1", "B1"), ("M1", "B*"), ("HGB", "B*"), ("HGB", "M1"), ("Ridge", "M1"))
    boots = {f"{a}-{b}": bootstrap(preds[a], preds[b], y, v, nvm, rng) for a, b in pairs}
    rec.write("**VM 부트스트랩 1000회 (음수면 앞쪽이 더 좋음)**")
    rec.table(pd.DataFrame([{"비교": k, "차이": b["diff"], "하한": b["ci_low"], "상한": b["ci_high"]} for k, b in boots.items()]))
    return {"mae": dict(zip(overall.모델, overall.MAE)), "boot": boots}


def full_set_mask(ctx: dict) -> np.ndarray:
    return ctx["tv"].eval_coverage.to_numpy() >= FULL_COVERAGE


def phase_validation(rec: Record) -> None:
    rng = np.random.default_rng(SEED)
    fz = check_freeze()
    rec.log(f"동결 체크섬 일치: 문서 `{fz['plan_sha256'][:12]}…`, §7 `{fz['section7_sha256'][:12]}…`")
    for n in self_test():
        rec.log("자체 검사 통과: " + n)
    ctx = prepare(rec)
    info = ctx["info"]
    (OUT / "split_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    ctx["tab"].to_csv(OUT / "vm_split_counts.csv", index=False)
    ctx["tab"][ctx["tab"].excluded].to_csv(OUT / "excluded_vms.csv", index=False)
    ctx["daily"].to_csv(OUT / "daily_vm_counts.csv", index=False)
    rec.log(f"대상 VM {info['n_vm_target']:,}개, 행: 학습 {info['rows']['train']:,}, 검증 {info['rows']['val']:,}, "
            f"평가 {info['rows']['eval']:,}(행 수만 계산). VM당 학습 행 중앙값 {info['median_train_rows_per_vm']:.0f}")
    fs = full_set_mask(ctx)
    rec.log(f"VM 집합: 평가 구간 내내 관측 {int(fs.sum())}개, 중간에 빠짐 {int((~fs).sum())}개 (유효 행 비율 {FULL_COVERAGE:.0%} 기준)")
    d = read_pre_cut2(ctx["cut2"], ctx["kept"])
    assert d.ts.max() < ctx["cut2"]
    vms = ctx["tv"].vm_id.to_numpy()
    sample = set(rng.choice(vms, size=N_INVARIANCE_VMS, replace=False).tolist())
    data = assemble(d, ctx, ("train", "val"), sample)
    del d
    tr, va = data["segments"]["train"], data["segments"]["val"]
    assert tr["end"].max() < ctx["cut1"] and va["end"].max() < ctx["cut2"] and va["start"].min() >= ctx["cut1"]
    rec.log("G3① 통과: 학습·검증 타깃 창 끝이 각각 cut₁, cut₂보다 앞섬")
    inv = invariance(data["series"], ctx["cut1"], ctx["cut2"], ("train", "val"), rng)
    rec.log(f"G3② 통과: 학습 {inv['train']}행, 검증 {inv['val']}행에서 미래 값 변경에 동적 피처 불변")

    base = base_preds(va, data["b0"])
    nvm = len(vms)
    rule = np.column_stack([per_vm_mae(np.abs(base[r] - va["y"]), va["v"], nvm) for r in RULES])
    pick = rule.argmin(1)
    bstar = pd.DataFrame({"vm_id": vms, "selected_rule": np.array(RULES)[pick], "val_mae_selected": rule[np.arange(nvm), pick],
                          **{f"val_mae_{r}": rule[:, i] for i, r in enumerate(RULES)}})
    bstar.to_csv(OUT / "bstar_selection.csv", index=False)
    rec.log("B* 선택 저장: " + ", ".join(f"{r} {int((pick == i).sum())}개" for i, r in enumerate(RULES)))

    t = time.time()
    m1 = fit_lad(tr["X"], tr["y"])
    rec.log(f"M1 LAD: IRLS {m1['iters']}회, 수렴 {m1['converged']}, 학습 목적함수 {m1['objective']:.6f}, {time.time() - t:.0f}초")
    ridge = fit_spec(tr["X"], tr["y"], "raw", "l2", RIDGE_ALPHA)
    t = time.time()
    hgb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                        min_samples_leaf=50, random_state=0).fit(tr["X"], tr["y"])
    rec.log(f"참고 HGB: 반복 {hgb.n_iter_}회, {time.time() - t:.0f}초")
    y_shuf = tr["y"].copy()
    for s, e in zip(*group_bounds(tr["v"])):
        y_shuf[s:e] = rng.permutation(y_shuf[s:e])
    shuf = fit_lad(tr["X"], y_shuf)
    rec.log(f"타깃 섞기 M1: IRLS {shuf['iters']}회, 수렴 {shuf['converged']}")
    models = {"M1": m1, "Ridge": ridge, "HGB": hgb, "shuffled_M1": shuf, "pick": pick, "b0": data["b0"],
              "stats": data["stats"], "vms": vms}
    joblib.dump(models, MODELS)
    model_sha = sha256(MODELS)
    rec.log(f"모델 저장 `{model_sha[:12]}…` (평가 전 고정)")

    preds = all_preds(va, data["b0"], pick, models)
    res = report(rec, "검증 구간", "val_", va, preds, data["stats"], vms, fs, rng)
    shuf_val = mae(predict_lad(shuf, va["X"]), va["y"])
    g2 = res["mae"]["M1"] < res["mae"]["B1"]
    g3c = shuf_val >= SHUFFLE_MARGIN * res["mae"]["B0"]
    rec.log(f"사전 점검: G2① 검증 M1 {res['mae']['M1']:.4f} vs B1 {res['mae']['B1']:.4f} → {'통과' if g2 else '불통과'}")
    rec.log(f"참고: G3③ 검증 구간 값 섞은 M1 {shuf_val:.4f}, 0.95×B0 {SHUFFLE_MARGIN * res['mae']['B0']:.4f} → {'통과' if g3c else '불통과'}")
    pre = {"finished": dt.datetime.now().isoformat(timespec="seconds"), "plan_sha256": fz["plan_sha256"],
           "section7_sha256": fz["section7_sha256"], "models_sha256": model_sha, "script_sha256": sha256(Path(__file__)),
           "bstar_sha256": sha256(OUT / "bstar_selection.csv"),
           "val_X_sha256": hashlib.sha256(va["X"].tobytes()).hexdigest(), "val_mae": res["mae"], "G3_1": True, "G3_2": True,
           "G2_1_val": bool(g2), "G3_3_val_reference": {"pass": bool(g3c), "shuffle_mae": shuf_val, "b0_mae": res["mae"]["B0"]},
           "invariance_rows": inv, "evaluation_gate_open": bool(g2), "evaluation_values_used": False, "M1": {
               "iters": m1["iters"], "converged": m1["converged"], "objective": m1["objective"]}}
    PRECHECK.write_text(json.dumps(pre, indent=2, ensure_ascii=False), encoding="utf-8")
    rec.log(f"평가 구간 개방 조건: {'충족' if g2 else '미충족'}")


def phase_rehearse(rec: Record) -> None:
    """평가 단계 코드를 검증 구간에 그대로 돌려 결과가 사전 점검과 같은지 본다. 평가 구간 값은 쓰지 않는다."""
    check_freeze()
    pre = json.loads(PRECHECK.read_text(encoding="utf-8"))
    assert sha256(MODELS) == pre["models_sha256"]
    models = joblib.load(MODELS)
    ctx = prepare(rec)
    d = read_pre_cut2(ctx["cut2"], ctx["kept"])
    data = assemble(d, ctx, ("val",), None)
    del d
    va = data["segments"]["val"]
    assert hashlib.sha256(va["X"].tobytes()).hexdigest() == pre["val_X_sha256"], "검증 행렬이 재현되지 않음"
    assert np.array_equal(data["b0"], models["b0"]) and np.array_equal(data["stats"], models["stats"])
    preds = all_preds(va, data["b0"], models["pick"], models)
    quiet = Record(OUT / "rehearsal_log.md")
    res = report(quiet, "예행: 검증 구간", "rehearsal_", va, preds, data["stats"], data["vms"], full_set_mask(ctx),
                 np.random.default_rng(SEED))
    for k, v in pre["val_mae"].items():
        assert abs(res["mae"][k] - v) < 1e-9, f"{k} 예행 MAE 불일치"
    rec.log("예행 통과: 평가 코드 경로가 검증 행렬·B0·VM 통계·모델 MAE를 그대로 재현")


def phase_evaluate(rec: Record) -> None:
    fz = check_freeze()
    pre = json.loads(PRECHECK.read_text(encoding="utf-8"))
    assert pre["evaluation_gate_open"] is True, "사전 점검 불통과: 평가 구간을 열 수 없음"
    assert pre["plan_sha256"] == fz["plan_sha256"] and pre["section7_sha256"] == fz["section7_sha256"]
    assert sha256(MODELS) == pre["models_sha256"] and sha256(OUT / "bstar_selection.csv") == pre["bstar_sha256"]
    assert sha256(Path(__file__)) == pre["script_sha256"], "사전 점검 이후 스크립트가 바뀜"
    rng = np.random.default_rng(SEED)
    models = joblib.load(MODELS)
    ctx = prepare(rec)
    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # 이미 열렸으면 여기서 실패한다
    os.write(fd, dt.datetime.now().isoformat(timespec="seconds").encode())
    os.close(fd)
    rec.log("평가 구간 개방 (잠금 파일 생성)")
    d = read_pre_cut2(np.inf, ctx["kept"])
    vms = ctx["tv"].vm_id.to_numpy()
    sample = set(np.random.default_rng(SEED).choice(vms, size=N_INVARIANCE_VMS, replace=False).tolist())
    data = assemble(d, ctx, ("val", "eval"), sample)
    del d
    va, ev = data["segments"]["val"], data["segments"]["eval"]
    assert hashlib.sha256(va["X"].tobytes()).hexdigest() == pre["val_X_sha256"], "평가 값을 읽은 뒤 검증 피처가 바뀜"
    assert np.array_equal(data["b0"], models["b0"]) and np.array_equal(data["stats"], models["stats"])
    assert ev["start"].min() >= ctx["cut2"]
    inv = invariance(data["series"], ctx["cut1"], ctx["cut2"], ("eval",), rng)
    rec.log(f"G3② 평가 행 {inv['eval']}개 미래 불변 통과. 평가 값을 읽은 뒤에도 검증 피처 동일")
    preds = all_preds(ev, data["b0"], models["pick"], models)
    res = report(rec, "평가 구간", "eval_", ev, preds, data["stats"], vms, full_set_mask(ctx), rng)
    shuf = mae(predict_lad(models["shuffled_M1"], ev["X"]), ev["y"])
    M = res["mae"]
    g1 = M["B1"] < M["B0"]
    g2a = pre["val_mae"]["M1"] < pre["val_mae"]["B1"] and M["M1"] < M["B1"]
    g2b = res["boot"]["M1-B1"]["ci_high"] < 0
    g3c = shuf >= SHUFFLE_MARGIN * M["B0"]
    g2, g3 = g2a and g2b, g3c
    verdict = ("판정 보류" if not g3 else "부적합" if not g1 else "부적합 (현재 피처 기준)" if not g2 else "적합")
    gates = [("G1", "평가 B1 < B0", f"{M['B1']:.4f} < {M['B0']:.4f}", g1),
             ("G2①", "검증·평가 모두 M1 < B1", f"검증 {pre['val_mae']['M1']:.4f}/{pre['val_mae']['B1']:.4f}, 평가 {M['M1']:.4f}/{M['B1']:.4f}", g2a),
             ("G2②", "평가 M1−B1 95% 상한 < 0", f"상한 {res['boot']['M1-B1']['ci_high']:.4f}", g2b),
             ("G3①", "경계 assert", "통과", True), ("G3②", "미래 불변", "통과", True),
             ("G3③", "섞은 M1 ≥ 0.95×B0", f"{shuf:.4f} ≥ {SHUFFLE_MARGIN * M['B0']:.4f}", g3c)]
    rec.write("**공식 관문 판정**")
    rec.table(pd.DataFrame([{"관문": a, "조건": b, "값": c, "결과": "통과" if ok else "불통과"} for a, b, c, ok in gates]))
    rec.log(f"**최종 판정: {verdict}**")
    out = {"verdict": verdict, "finished": dt.datetime.now().isoformat(timespec="seconds"), "plan_sha256": fz["plan_sha256"],
           "section7_sha256": fz["section7_sha256"], "models_sha256": pre["models_sha256"],
           "gates": [{"gate": a, "condition": b, "value": c, "pass": bool(ok)} for a, b, c, ok in gates],
           "eval_mae": M, "bootstrap": res["boot"], "shuffle_eval_mae": shuf}
    (OUT / "final_verdict.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", required=True, choices=("freeze", "validation", "rehearse", "evaluate"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rec = Record(RECORD)
    rec.write(f"\n## v1.1 공식 실행: {args.phase} ({dt.datetime.now():%Y-%m-%d %H:%M:%S} 시작)\n")
    {"freeze": phase_freeze, "validation": phase_validation, "rehearse": phase_rehearse, "evaluate": phase_evaluate}[args.phase](rec)
    rec.log(f"{args.phase} 단계 완료. {time.time() - rec.t0:.0f}초")


if __name__ == "__main__":
    main()
