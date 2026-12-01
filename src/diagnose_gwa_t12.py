"""GWA-T-12 후속 분석: 슬롯 격자 보정과 Ridge(M1)가 B1에 진 원인 진단.

실행: ml_confo_verifi 폴더에서 `.venv/bin/python -m src.diagnose_gwa_t12`

- 평가 구간(ts >= cut2)의 CPU·디스크 값은 쓰지 않는다. 시각·코어 수만 VM 자격과 행 수 계산에 쓴다.
- v1.0 결과(`results/gwa_t12_validation`)와 `validate_gwa_t12.py`는 바꾸지 않는다.
- 후보는 아래 SPECS로 미리 고정한다. 검증 구간을 시간순으로 A·B로 나눠 A에서 고르고 B에서 확인한다.
- 이 결과는 진단이다. M1 정의 변경과 격자 변경은 계획서 개정과 팀 확인이 필요하다.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, solve
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import ROOT, SEED, STEP_SEC
from .validate_gwa_t12 import (ALPHAS, CLEAN_CSV, CLEAN_SHA, DYNAMIC, FEATURES, GROUPS, IDX, MIN_TRAIN_SLOTS, OUT_DATA,
                               RECORD, RULES, Record, bootstrap, dynamic_features, group_bounds, per_vm_mae,
                               read_index, read_pre_cut2, ridge_design, score, sha256, split_masks, strict_mask,
                               vm_statistics)

OUT2 = ROOT / "results" / "gwa_t12_diagnosis"
CPU_COLS = [IDX[n] for n in FEATURES if n.startswith("x_lag") or n.startswith("max_") or n.startswith("mean_")
            or n in ("y_lag288", "y_lag576", "y_lag2016", "y_med7")]
VM_COLS = [IDX["vm_mean"], IDX["vm_std"], IDX["vm_p99"]]
SPECS = (("M1 Ridge", "raw", "l2"), ("C1 LAD", "raw", "l1"), ("C2 스케일 Ridge", "scaled", "l2"),
         ("C3 스케일 LAD", "scaled", "l1"), ("C4 로그 Ridge", "log", "l2"), ("C5 로그 LAD", "log", "l1"))
STABLE_EPS = 0.1


def anchored_grid(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """간격을 따라 슬롯을 잇고, 긴 공백이거나 실제 시각과 2슬롯 이상 어긋나면 절대 시각으로 다시 맞춘다."""
    n, t0 = len(ts), int(ts[0])
    sl, keep = np.zeros(n, np.int64), np.ones(n, bool)
    tl, prev = ts.tolist(), 0
    for i in range(1, n):
        gap = tl[i] - tl[i - 1]
        if gap < STEP_SEC / 2:
            sl[i], keep[i] = prev, False
            continue
        absolute = int(np.rint((tl[i] - t0) / STEP_SEC))
        prev = prev + 1 if gap < 1.5 * STEP_SEC and abs(absolute - (prev + 1)) <= 1 else max(prev + 1, absolute)
        sl[i] = prev
    return sl, keep


def scale_of(X: np.ndarray) -> np.ndarray:
    return np.maximum(X[:, IDX["vm_p99"]], 1.0)


def transform(X: np.ndarray, s: np.ndarray, kind: str) -> np.ndarray:
    Z = ridge_design(X)
    if kind == "scaled":
        Z[:, CPU_COLS] /= s[:, None]
        Z[:, VM_COLS] = np.log1p(Z[:, VM_COLS])
    elif kind == "log":
        Z[:, CPU_COLS] = np.log1p(Z[:, CPU_COLS])
        Z[:, VM_COLS] = np.log1p(Z[:, VM_COLS])
    return Z


def forward(y: np.ndarray, s: np.ndarray, kind: str) -> np.ndarray:
    return y / s if kind == "scaled" else np.log1p(y) if kind == "log" else y


def inverse(p: np.ndarray, s: np.ndarray, kind: str) -> np.ndarray:
    return p * s if kind == "scaled" else np.expm1(p) if kind == "log" else p


def safe_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        return solve(A, b, assume_a="pos")
    except LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def fit_l2(Z: np.ndarray, t: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    b0 = float(t.mean())
    coef = safe_solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (t - b0))
    return b0, coef


def fit_l1(Z: np.ndarray, t: np.ndarray, alpha: float, max_iter: int = 40, tol: float = 1e-5,
           delta: float = 1e-4, chunk: int = 500_000) -> tuple[float, np.ndarray, int]:
    """IRLS로 절대 오차를 최소화한다. 목적함수가 가장 낮았던 계수를 돌려준다."""
    b0, coef = fit_l2(Z, t, alpha)
    res = t - (Z @ coef + b0)
    best_obj, best = float(np.abs(res).mean()), (b0, coef)
    p, stall, it = Z.shape[1], 0, 0
    for it in range(1, max_iter + 1):
        w = 1.0 / np.maximum(np.abs(res), delta)
        w /= w.mean()
        A, b = np.zeros((p + 1, p + 1)), np.zeros(p + 1)
        for i in range(0, len(t), chunk):
            C = np.c_[np.ones(len(t[i:i + chunk])), Z[i:i + chunk]]
            CW = C * w[i:i + chunk, None]
            A += CW.T @ C
            b += CW.T @ t[i:i + chunk]
        A[np.arange(1, p + 1), np.arange(1, p + 1)] += alpha
        sol = safe_solve(A, b)
        b0, coef = float(sol[0]), sol[1:]
        res = t - (Z @ coef + b0)
        obj = float(np.abs(res).mean())
        improved = (best_obj - obj) / max(best_obj, 1e-12)
        if obj < best_obj:
            best_obj, best = obj, (b0, coef)
        stall = stall + 1 if improved < tol else 0
        if stall >= 2:
            break
    return best[0], best[1], it


def fit_spec(X: np.ndarray, y: np.ndarray, kind: str, loss: str, alpha: float) -> dict:
    s = scale_of(X)
    Z = transform(X, s, kind)
    t = forward(y, s, kind)
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    if loss == "l2":
        b0, coef = fit_l2(Z, t, alpha)
        iters = 0
    else:
        b0, coef, iters = fit_l1(Z, t, alpha)
    return {"kind": kind, "mu": mu, "sd": sd, "b0": b0, "coef": coef, "iters": iters}


def predict(m: dict, X: np.ndarray) -> np.ndarray:
    s = scale_of(X)
    Z = (transform(X, s, m["kind"]) - m["mu"]) / m["sd"]
    return inverse(Z @ m["coef"] + m["b0"], s, m["kind"])


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def build(d: pd.DataFrame, grids: dict, vms: np.ndarray, n_tr: int, n_va: int, cut1: float, cut2: float, keep_vms: set):
    p = len(FEATURES)
    Xtr, ytr, vtr, etr = np.empty((n_tr, p)), np.empty(n_tr), np.empty(n_tr, np.int32), np.empty(n_tr, np.int64)
    Xva, yva, vva, eva, sva = (np.empty((n_va, p)), np.empty(n_va), np.empty(n_va, np.int32),
                               np.empty(n_va, np.int64), np.empty(n_va, np.int64))
    b0, stats, series, i_tr, i_va = np.empty(len(vms)), np.empty((len(vms), 4)), {}, 0, 0
    dv, dt_, dc, dcpu, dd = (d[c].to_numpy() for c in ("vm", "ts", "cores", "cpu", "disk"))
    starts, ends = group_bounds(dv)
    bounds = {int(dv[s]): (s, e) for s, e in zip(starts, ends)}
    for j, vm in enumerate(vms.tolist()):
        R = grids[vm]
        s, e = bounds[vm]
        slots = np.flatnonzero(R >= 0)
        known = R[slots]
        pos = np.searchsorted(known, dt_[s:e])
        pos_clip = np.minimum(pos, len(known) - 1)
        hit = known[pos_clip] == dt_[s:e]
        assert int(hit.sum()) == int((known < cut2).sum()), f"VM {vm}: 격자와 적재 행 불일치"
        sl = slots[pos_clip[hit]]
        N = len(R)
        x, disk, cores = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
        x[sl], disk[sl], cores[sl] = dcpu[s:e][hit], dd[s:e][hit], dc[s:e][hit]
        F, y = dynamic_features(x, disk, R)
        st = vm_statistics(x, R, cores, cut1)
        tr, va, _, end = split_masks(R, cut1, cut2)
        ok = ~np.isnan(F).any(1) & ~np.isnan(y)
        assert np.array_equal(ok & (tr | va), strict_mask(R >= 0) & (tr | va)), f"VM {vm}: 값·측정 마스크 불일치"
        stats[j], b0[j] = st, np.median(y[tr & ~np.isnan(y)])
        a, b = np.flatnonzero(ok & tr), np.flatnonzero(ok & va)
        Xtr[i_tr:i_tr + len(a), :len(DYNAMIC)], Xtr[i_tr:i_tr + len(a), len(DYNAMIC):] = F[a], st
        ytr[i_tr:i_tr + len(a)], vtr[i_tr:i_tr + len(a)], etr[i_tr:i_tr + len(a)] = y[a], j, end[a]
        Xva[i_va:i_va + len(b), :len(DYNAMIC)], Xva[i_va:i_va + len(b), len(DYNAMIC):] = F[b], st
        yva[i_va:i_va + len(b)], vva[i_va:i_va + len(b)] = y[b], j
        eva[i_va:i_va + len(b)], sva[i_va:i_va + len(b)] = end[b], R[b]
        i_tr, i_va = i_tr + len(a), i_va + len(b)
        if vm in keep_vms:
            series[vm] = (x, disk, cores, R)
    assert i_tr == n_tr and i_va == n_va
    return Xtr, ytr, vtr, etr, Xva, yva, vva, eva, sva, b0, stats, series


def main() -> None:
    OUT2.mkdir(parents=True, exist_ok=True)
    rec = Record(RECORD)
    rec.write(f"\n## 후속 실행: 격자 보정과 Ridge 원인 분석 ({dt.datetime.now():%Y-%m-%d %H:%M:%S} 시작)\n")
    rng = np.random.default_rng(SEED)

    rec.stage("A0. 입력 확인과 격자 자체 검사")
    assert sha256(CLEAN_CSV) == CLEAN_SHA
    t = 1_376_000_000 + np.cumsum(np.r_[0, np.full(3000, 301)])
    sl, kp = anchored_grid(t)
    assert kp.all() and (np.abs(t - (t[0] + STEP_SEC * sl)) <= 1.5 * STEP_SEC).all()
    t2 = np.array([0, 300, 301, 600, 1500, 1800]) + 1_376_000_000
    sl2, kp2 = anchored_grid(t2)
    assert sl2.tolist() == [0, 1, 1, 2, 5, 6] and kp2.tolist() == [True, True, False, True, True, True]
    rec.log("정제 CSV 체크섬 일치. 격자 단위 검사 통과(드리프트, 근접 측정 제거, 실제 공백 유지)")

    rec.stage("A1. 보정 격자와 분할")
    v_idx, t_idx, kept = read_index(rec)
    T0, T1 = int(t_idx.min()), int(t_idx.max())
    cut1, cut2 = T0 + 0.70 * (T1 - T0), T0 + 0.85 * (T1 - T0)
    v1 = json.loads((OUT_DATA / "split_info.json").read_text(encoding="utf-8"))
    assert (T0, T1, cut1, cut2) == (v1["T0"], v1["T1"], v1["cut1"], v1["cut2"]), "v1.0과 분할 시점이 다름"
    grids, rows, n_drop, n_empty, align = {}, [], 0, 0, []
    for s, e in zip(*group_bounds(v_idx)):
        vm, ts = int(v_idx[s]), t_idx[s:e]
        sl, kp = anchored_grid(ts)
        N = int(sl[kp][-1]) + 1
        R = np.full(N, -1, np.int64)
        R[sl[kp]] = ts[kp]
        P = R >= 0
        n_drop += int((~kp).sum())
        n_empty += int((~P).sum())
        align.append(np.abs(ts[kp] - (ts[0] + STEP_SEC * sl[kp])))
        tr, va, ev, _ = split_masks(R, cut1, cut2)
        ok = strict_mask(P)
        n_train_slots = int((P & (R < cut1)).sum())
        eligible = n_train_slots >= MIN_TRAIN_SLOTS and bool((ok & ev).any())
        rows.append({"vm_id": vm, "n_slots": N, "n_train_active": n_train_slots, "n_train_rows": int((ok & tr).sum()),
                     "n_val_rows": int((ok & va).sum()), "n_eval_rows": int((ok & ev).sum()), "eligible": eligible})
        if eligible:
            grids[vm] = R
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT2 / "vm_split_counts_fixed_grid.csv", index=False)
    tv = tab[tab.eligible]
    v1_tab = pd.read_csv(OUT_DATA / "vm_split_counts.csv")
    assert set(tv.vm_id) == set(v1_tab[~v1_tab.excluded].vm_id), "대상 VM 집합이 v1.0과 다름"
    a = np.concatenate(align)
    v1_t = v1_tab[~v1_tab.excluded]
    grid_cmp = pd.DataFrame([
        {"항목": "빈 슬롯", "v1.0 격자": v1["n_empty_slots"], "보정 격자": n_empty},
        {"항목": "슬롯 충돌·근접 측정으로 뺀 행", "v1.0 격자": v1["n_slot_collisions"], "보정 격자": n_drop},
        {"항목": "대상 VM", "v1.0 격자": len(v1_t), "보정 격자": len(tv)},
        {"항목": "학습 행", "v1.0 격자": int(v1_t.n_train_rows.sum()), "보정 격자": int(tv.n_train_rows.sum())},
        {"항목": "검증 행", "v1.0 격자": int(v1_t.n_val_rows.sum()), "보정 격자": int(tv.n_val_rows.sum())},
        {"항목": "평가 행 수(값 미사용)", "v1.0 격자": int(v1_t.n_eval_rows.sum()), "보정 격자": int(tv.n_eval_rows.sum())},
    ])
    grid_cmp.to_csv(OUT2 / "grid_comparison.csv", index=False)
    rec.table(grid_cmp)
    rec.log(f"보정 격자와 실제 시각의 차이: 중앙값 {np.median(a):.0f}초, 99% {np.percentile(a, 99):.0f}초, 최대 {a.max():.0f}초")
    del v_idx, t_idx, align, a

    rec.stage("A2. 피처 생성과 누수 검사 (보정 격자)")
    d = read_pre_cut2(cut2, kept)
    assert d.ts.max() < cut2
    vms = tv.vm_id.to_numpy()
    sample = set(rng.choice(vms, size=50, replace=False).tolist())
    Xtr, ytr, vtr, etr, Xva, yva, vva, eva, sva, b0, stats, series = build(
        d, grids, vms, int(tv.n_train_rows.sum()), int(tv.n_val_rows.sum()), cut1, cut2, sample)
    del d
    assert etr.max() < cut1 and eva.max() < cut2 and sva.min() >= cut1
    assert not np.isnan(Xtr).any() and not np.isnan(Xva).any()
    assert (Xtr[:, CPU_COLS] >= 0).all() and (Xva[:, CPU_COLS] >= 0).all()
    n_inv = 0
    for vm, (x, disk, cores, R) in series.items():
        F, _ = dynamic_features(x, disk, R)
        st = vm_statistics(x, R, cores, cut1)
        _, va, _, _ = split_masks(R, cut1, cut2)
        ids = np.flatnonzero(strict_mask(R >= 0) & va)
        for t_ in rng.choice(ids, size=min(4, len(ids)), replace=False) if len(ids) else []:
            x2, d2 = x.copy(), disk.copy()
            x2[t_ + 1:] += rng.uniform(1, 50, len(x) - t_ - 1)
            d2[t_ + 1:] += rng.uniform(1, 50, len(x) - t_ - 1)
            F2, _ = dynamic_features(x2, d2, R)
            assert np.array_equal(F[t_], F2[t_], equal_nan=True)
            assert np.array_equal(st, vm_statistics(x2, R, cores, cut1))
            n_inv += 1
    del series
    rec.log(f"학습 {Xtr.shape}, 검증 {Xva.shape}. 경계 assert 통과, 검증 행 {n_inv}개 미래 불변 통과")

    rec.stage("A3. 원래 정의의 기준선·M1 재계산 (보정 격자, 검증 전체)")
    nvm = len(vms)
    preds = {"B0": b0[vva], "B1": Xva[:, IDX["max_6"]].copy(), "B2": Xva[:, IDX["y_lag288"]].copy(),
             "B3": Xva[:, IDX["y_med7"]].copy()}
    mid = (cut1 + cut2) / 2
    A, B = eva < mid, sva >= mid
    rec.log(f"검증 분할 시점 {pd.to_datetime(mid, unit='s'):%Y-%m-%d %H:%M} UTC. A {int(A.sum()):,}행, B {int(B.sum()):,}행, "
            f"경계 간격으로 뺀 행 {int((~A & ~B).sum()):,}개")
    rule_all = np.column_stack([per_vm_mae(np.abs(preds[r] - yva), vva, nvm) for r in RULES])
    preds["B*"] = np.choose(rule_all.argmin(1)[vva], [preds[r] for r in RULES])

    a_idx, b_idx = np.flatnonzero(A), np.flatnonzero(B)
    rule_a = np.column_stack([per_vm_mae(np.abs(preds[r][a_idx] - yva[a_idx]), vva[a_idx], nvm) for r in RULES])
    no_a = np.isnan(rule_a).any(1)
    pick_a = np.where(no_a, RULES.index("B1"), np.nan_to_num(rule_a, nan=np.inf).argmin(1))
    bstar_ab = np.choose(pick_a[vva], [preds[r] for r in RULES])
    pd.DataFrame({"vm_id": vms, "rule_selected_on_A": np.array(RULES)[pick_a], "no_A_rows": no_a}).to_csv(
        OUT2 / "bstar_selected_on_val_A.csv", index=False)
    rec.log(f"A 구간으로 고른 B*: 행이 없어 B1으로 둔 VM {int(no_a.sum())}개")

    alpha_rows = []
    for al in ALPHAS:
        m = fit_spec(Xtr, ytr, "raw", "l2", al)
        alpha_rows.append({"alpha": al, "val_A_MAE": mae(predict(m, Xva[a_idx]), yva[a_idx])})
    alpha = min(alpha_rows, key=lambda r: r["val_A_MAE"])["alpha"]
    pd.DataFrame(alpha_rows).to_csv(OUT2 / "ridge_alpha_on_val_A.csv", index=False)
    rec.log(f"M1 α = {alpha:g} (A 구간 MAE 기준, 후보 간 차이 "
            f"{max(r['val_A_MAE'] for r in alpha_rows) - min(r['val_A_MAE'] for r in alpha_rows):.6f})")
    t_h = time.time()
    hgb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                        min_samples_leaf=50, random_state=0).fit(Xtr, ytr)
    hgb_val = hgb.predict(Xva)
    rec.log(f"참고 HGB 학습 {time.time() - t_h:.0f}초, 반복 {hgb.n_iter_}회")

    rec.stage("A4. 사전 고정 후보 비교 (A에서 선택, B에서 확인)")
    models, cand_pred, cand_rows = {}, {}, []
    for name, kind, loss in SPECS:
        t_f = time.time()
        m = fit_spec(Xtr, ytr, kind, loss, alpha)
        models[name] = (m, kind, loss)
        cand_pred[name] = predict(m, Xva)
        tr_pred = predict(m, Xtr)
        cand_rows.append({"후보": name, "학습 MAE": mae(tr_pred, ytr), "검증 전체 MAE": mae(cand_pred[name], yva),
                          "검증A MAE": mae(cand_pred[name][a_idx], yva[a_idx]),
                          "검증B MAE": mae(cand_pred[name][b_idx], yva[b_idx]),
                          "B 개선율 vs B1": 1 - mae(cand_pred[name][b_idx], yva[b_idx]) / mae(preds["B1"][b_idx], yva[b_idx]),
                          "B 개선율 vs B*(A선택)": 1 - mae(cand_pred[name][b_idx], yva[b_idx]) / mae(bstar_ab[b_idx], yva[b_idx]),
                          "B 과소예측": float((cand_pred[name][b_idx] < yva[b_idx]).mean())})
        rec.log(f"{name}: {time.time() - t_f:.0f}초, IRLS 반복 {m['iters']}회")
    refs = {"B1": preds["B1"], "B*(A선택)": bstar_ab, "HGB(참고)": hgb_val}
    ref_rows = [{"후보": k, "학습 MAE": np.nan, "검증 전체 MAE": mae(v, yva), "검증A MAE": mae(v[a_idx], yva[a_idx]),
                 "검증B MAE": mae(v[b_idx], yva[b_idx]),
                 "B 개선율 vs B1": 1 - mae(v[b_idx], yva[b_idx]) / mae(preds["B1"][b_idx], yva[b_idx]),
                 "B 개선율 vs B*(A선택)": 1 - mae(v[b_idx], yva[b_idx]) / mae(bstar_ab[b_idx], yva[b_idx]),
                 "B 과소예측": float((v[b_idx] < yva[b_idx]).mean())} for k, v in refs.items()]
    cand_tab = pd.DataFrame(cand_rows + ref_rows)
    cand_tab.to_csv(OUT2 / "candidate_comparison.csv", index=False)
    rec.table(cand_tab)

    best = min(cand_rows, key=lambda r: r["검증A MAE"])["후보"]
    def boot_b(p, q):
        u, vi = np.unique(vva[b_idx], return_inverse=True)
        return bootstrap(p[b_idx], q[b_idx], yva[b_idx], vi, len(u), rng)
    boots = {f"{best} − B1 (B)": boot_b(cand_pred[best], preds["B1"]),
             f"{best} − B*(A선택) (B)": boot_b(cand_pred[best], bstar_ab),
             "M1 Ridge − B1 (B)": boot_b(cand_pred["M1 Ridge"], preds["B1"]),
             f"HGB − {best} (B)": boot_b(hgb_val, cand_pred[best])}
    rec.log(f"A 구간 MAE 최저 후보: **{best}**")
    rec.write("\n**검증 B 구간 VM 부트스트랩 1000회 (음수면 앞쪽이 더 좋음)**")
    rec.table(pd.DataFrame([{"비교": k, "차이": v["diff"], "하한": v["ci_low"], "상한": v["ci_high"]} for k, v in boots.items()]))

    _, kind, loss = models[best]
    y_shuf = ytr.copy()
    for s, e in zip(*group_bounds(vtr)):
        y_shuf[s:e] = rng.permutation(y_shuf[s:e])
    shuf = predict(fit_spec(Xtr, y_shuf, kind, loss, alpha), Xva)
    shuf_b, b0_b = mae(shuf[b_idx], yva[b_idx]), mae(preds["B0"][b_idx], yva[b_idx])
    rec.log(f"{best} 타깃 섞기(B 구간): MAE {shuf_b:.4f}, B0 {b0_b:.4f} → {'통과' if shuf_b >= b0_b else '불통과'}")
    del y_shuf, shuf

    rec.stage("A5. M1이 B1에 진 원인 (보정 격자, 검증 전체)")
    m1, b1 = cand_pred["M1 Ridge"], preds["B1"]
    tr_m1 = predict(models["M1 Ridge"][0], Xtr)
    tr_b1 = Xtr[:, IDX["max_6"]]
    rec.log(f"학습 구간: M1 MAE {mae(tr_m1, ytr):.4f}, B1 MAE {mae(tr_b1, ytr):.4f} / 검증 구간: M1 {mae(m1, yva):.4f}, B1 {mae(b1, yva):.4f}")
    rec.log(f"RMSE: M1 {np.sqrt(((m1 - yva) ** 2).mean()):.4f}, B1 {np.sqrt(((b1 - yva) ** 2).mean()):.4f}")
    em, eb, nrow = np.abs(m1 - yva), np.abs(b1 - yva), len(yva)
    m_vm = stats[:, 1]
    grp = np.select([m_vm < 1, m_vm < 5, m_vm <= 20], [0, 1, 2], default=3)
    rows_g = []
    for g, name in enumerate(GROUPS):
        i = grp[vva] == g
        rows_g.append({"부하그룹": name, "VM수": int((grp == g).sum()), "행 비중": float(i.mean()), "M1 MAE": float(em[i].mean()),
                       "B1 MAE": float(eb[i].mean()), "M1 평균 편향": float((m1 - yva)[i].mean()),
                       "M1 중앙 편향": float(np.median((m1 - yva)[i])),
                       "전체 MAE 차이 기여": float((em[i].sum() - eb[i].sum()) / nrow)})
    gt = pd.DataFrame(rows_g)
    gt.to_csv(OUT2 / "m1_gap_by_load_group.csv", index=False)
    rec.write("\n**부하 그룹별 M1−B1 차이 (양수 기여 = M1이 짐)**")
    rec.table(gt)

    stable = eb < STABLE_EPS
    rows_s = []
    for label, i in (("B1 오차 < 0.1 (변화 없는 행)", stable), ("B1 오차 ≥ 0.1 (변화 있는 행)", ~stable)):
        rows_s.append({"행 종류": label, "행 비중": float(i.mean()), "M1 MAE": float(em[i].mean()), "B1 MAE": float(eb[i].mean()),
                       "전체 MAE 차이 기여": float((em[i].sum() - eb[i].sum()) / nrow)})
    st = pd.DataFrame(rows_s)
    st.to_csv(OUT2 / "m1_gap_by_stability.csv", index=False)
    rec.write("**변화 유무별 M1−B1 차이**")
    rec.table(st)

    vm_gap = (np.bincount(vva, weights=em, minlength=nvm) - np.bincount(vva, weights=eb, minlength=nvm)) / nrow
    order = np.argsort(-vm_gap)
    pos_total = vm_gap[vm_gap > 0].sum()
    top = pd.DataFrame({"vm_id": vms[order], "load_group": np.array(GROUPS)[grp[order]], "train_mean_cpu": m_vm[order],
                        "gap_contribution": vm_gap[order]})
    top.to_csv(OUT2 / "m1_gap_by_vm.csv", index=False)
    rec.log(f"M1이 진 VM {int((vm_gap > 0).sum())}개의 양수 기여 합 {pos_total:.4f}, 이긴 VM의 음수 기여 합 {vm_gap[vm_gap < 0].sum():.4f}")
    rec.log(f"상위 10개 VM이 양수 기여의 {vm_gap[order[:10]].sum() / pos_total:.1%}, 상위 50개 VM이 {vm_gap[order[:50]].sum() / pos_total:.1%}")

    res = {"status": "진단 결과이며 공식 판정이 아님", "evaluation_values_used": False, "alpha": alpha,
           "best_on_A": best, "bootstrap_on_B": boots, "shuffle_B": {"mae": shuf_b, "b0": b0_b}}
    (OUT2 / "diagnosis_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    assert sha256(CLEAN_CSV) == CLEAN_SHA
    manifest = {"finished": dt.datetime.now().isoformat(timespec="seconds"), "seed": SEED, "clean_csv_sha256": CLEAN_SHA,
                "script_sha256": sha256(Path(__file__)), "evaluation_values_used": False,
                "specs": [list(s) for s in SPECS]}
    (OUT2 / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    rec.log(f"완료. 정제 CSV 체크섬 동일. 총 {time.time() - rec.t0:.0f}초")


if __name__ == "__main__":
    main()
