"""검증 B 구간의 VM 구성 변화 점검. 평가 구간(ts >= cut2)의 CPU·디스크 값은 쓰지 않는다.

실행: ml_confo_verifi 폴더에서 `.venv/bin/python -m src.check_val_b_gwa_t12`
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .diagnose_gwa_t12 import OUT2, anchored_grid, build, fit_spec, mae, predict
from .validate_gwa_t12 import IDX, OUT_DATA, RULES, group_bounds, per_vm_mae, read_index, read_pre_cut2

DROP_START = pd.Timestamp("2013-09-05 12:00:00").timestamp()
LATE_START = pd.Timestamp("2013-09-06 00:00:00").timestamp()


class Quiet:
    def log(self, msg: str) -> None:
        print(msg, flush=True)


def main() -> None:
    info = json.loads((OUT_DATA / "split_info.json").read_text(encoding="utf-8"))
    cut1, cut2 = info["cut1"], info["cut2"]
    mid = (cut1 + cut2) / 2
    tab = pd.read_csv(OUT2 / "vm_split_counts_fixed_grid.csv")
    tv = tab[tab.eligible]
    v_idx, t_idx, kept = read_index(Quiet())
    wanted, grids = set(tv.vm_id.tolist()), {}
    for s, e in zip(*group_bounds(v_idx)):
        vm = int(v_idx[s])
        if vm in wanted:
            sl, kp = anchored_grid(t_idx[s:e])
            R = np.full(int(sl[kp][-1]) + 1, -1, np.int64)
            R[sl[kp]] = t_idx[s:e][kp]
            grids[vm] = R
    d = read_pre_cut2(cut2, kept)
    vms = tv.vm_id.to_numpy()
    Xtr, ytr, _, _, Xva, yva, vva, eva, sva, b0, _, _ = build(
        d, grids, vms, int(tv.n_train_rows.sum()), int(tv.n_val_rows.sum()), cut1, cut2, set())
    del d
    nvm = len(vms)
    preds = {"B0": b0[vva], "B1": Xva[:, IDX["max_6"]], "B2": Xva[:, IDX["y_lag288"]], "B3": Xva[:, IDX["y_med7"]]}
    pick = pd.read_csv(OUT2 / "bstar_selected_on_val_A.csv").set_index("vm_id").loc[vms, "rule_selected_on_A"]
    pick_i = pick.map({r: i for i, r in enumerate(RULES)}).to_numpy()
    bstar = np.choose(pick_i[vva], [preds[r] for r in RULES])
    m1 = predict(fit_spec(Xtr, ytr, "raw", "l2", 0.1), Xva)
    c1 = predict(fit_spec(Xtr, ytr, "raw", "l1", 0.1), Xva)

    late = np.zeros(nvm, bool)
    late[np.unique(vva[sva >= LATE_START])] = True
    sets = (("계속 관측 VM", late), ("9/6부터 빠지는 VM", ~late))
    periods = (("A", eva < mid), ("B 앞쪽 (~9/5 12:00)", (sva >= mid) & (sva < DROP_START)),
               ("B 뒤쪽 (9/5 12:00~)", sva >= DROP_START))
    rows = []
    for pname, pm in periods:
        for sname, vm_mask in sets:
            i = pm & vm_mask[vva]
            if not i.any():
                continue
            rows.append({"구간": pname, "VM 집합": sname, "VM수": int(len(np.unique(vva[i]))), "행수": int(i.sum()),
                         "B1 MAE": mae(preds["B1"][i], yva[i]), "M1 MAE": mae(m1[i], yva[i]),
                         "C1 LAD MAE": mae(c1[i], yva[i]), "B*(A선택) MAE": mae(bstar[i], yva[i]),
                         "C1 개선율 vs B1": 1 - mae(c1[i], yva[i]) / mae(preds["B1"][i], yva[i]),
                         "C1 개선율 vs B*": 1 - mae(c1[i], yva[i]) / mae(bstar[i], yva[i])})
    out = pd.DataFrame(rows)
    out.to_csv(OUT2 / "val_subperiod_by_vm_set.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(out.round(4).to_string(index=False))

    # 시각만 사용: 빠지는 VM의 마지막 빈 슬롯 위치
    last, length = [], []
    for j, vm in enumerate(vms.tolist()):
        if late[j]:
            continue
        R = grids[vm]
        t0 = R[R >= 0][0]
        g = t0 + 300 * np.arange(len(R))
        empty = np.flatnonzero((R < 0) & (g < cut2))
        if len(empty) == 0:
            last.append(np.nan)
            length.append(0)
            continue
        e = empty[-1]
        k = e
        while k > 0 and R[k - 1] < 0:
            k -= 1
        last.append(float(g[e]))
        length.append(e - k + 1)
    last, length = np.array(last), np.array(length)
    print(f"\n빠지는 VM {len(last)}개 중 cut2 이전 빈 슬롯이 없는 VM: {int(np.isnan(last).sum())}")
    s = pd.to_datetime(last[~np.isnan(last)], unit="s").floor("h")
    print("마지막 빈 슬롯 시각 상위:")
    print(pd.Series(s).value_counts().head(6).to_string())
    print("마지막 공백 길이(슬롯) 분포:", pd.Series(length[~np.isnan(last)]).describe().round(1).to_dict())


if __name__ == "__main__":
    main()
