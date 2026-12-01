"""타깃·피처 생성 (VM별 groupby, 누수 방지).
- 타깃 y_t = max(cpu[t+1 … t+H])
- 피처는 시점 t까지(t 포함)의 값만 쓴다. 이동 통계 창은 t에서 끝나고 타깃 창은 t+1에서 시작한다.
- 입력은 VM별로 '1행 = 5분'이 보장돼 있어야 한다(contract.validate의 간격 검사 통과).
"""
import numpy as np
import pandas as pd

from .config import DAY, H

CALENDAR_FEATURES = ["hour", "tod_sin", "tod_cos", "dow", "is_weekend"]
AUX_COLS = ["mem_kb", "disk_r", "disk_w", "net_rx", "net_tx"]


def _future_max(s: pd.Series, h: int = H) -> pd.Series:
    # rolling(h).max() 의 t+h 위치 = max(s[t+1..t+h]) → shift(-h)로 t에 붙인다
    return s.rolling(h).max().shift(-h)


def build_dataset(df: pd.DataFrame, include_calendar: bool = True, aux_cols=None,
                  lags: int = 11, windows=(6, 12, 36, DAY)):
    """반환: (data, FEATURES). data에는 vm_id, timestamp, source, step(VM 내 위치), y, 피처가 있다.
    include_calendar=False: Azure처럼 실제 날짜가 없는 출처를 섞을 때(출처 간 실험)."""
    aux_cols = [c for c in (AUX_COLS if aux_cols is None else aux_cols) if c in df.columns]
    df = df.sort_values(["vm_id", "timestamp"], kind="stable").reset_index(drop=True)
    g = df.groupby("vm_id", sort=False)["cpu_pct"]

    f = pd.DataFrame(index=df.index)
    if include_calendar:
        tod = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
        f["hour"] = df["timestamp"].dt.hour
        f["tod_sin"], f["tod_cos"] = np.sin(2 * np.pi * tod / 1440), np.cos(2 * np.pi * tod / 1440)
        f["dow"] = df["timestamp"].dt.dayofweek
        f["is_weekend"] = (f["dow"] >= 5).astype(int)

    f["cpu_now"] = df["cpu_pct"]
    for l in range(1, lags + 1):
        f[f"cpu_lag{l}"] = g.shift(l)
    for w in windows:
        r = g.rolling(w)
        f[f"cpu_rmean{w}"] = r.mean().reset_index(level=0, drop=True)
        f[f"cpu_rmax{w}"] = r.max().reset_index(level=0, drop=True)
        f[f"cpu_rstd{w}"] = r.std().reset_index(level=0, drop=True)
    fmax = g.transform(_future_max)
    fg = fmax.groupby(df["vm_id"], sort=False)
    f["cpu_yday_win_max"] = fg.shift(DAY)        # 어제 같은 30분 창 최댓값 (이미 지난 값)
    f["cpu_2day_win_max"] = fg.shift(2 * DAY)
    f["cpu_yday_now"] = g.shift(DAY)
    for c in aux_cols:
        f[f"{c}_now"] = df[c]
        f[f"{c}_rmean6"] = df.groupby("vm_id", sort=False)[c].rolling(6).mean().reset_index(level=0, drop=True)

    FEATURES = list(f.columns)
    meta = df[["vm_id", "timestamp", "source"]].assign(step=df.groupby("vm_id", sort=False).cumcount())
    for c in ("imputed", "outlier_flag"):
        if c in df.columns:
            meta[c] = df[c]
    data = pd.concat([meta, f, fmax.rename("y")], axis=1).dropna(subset=FEATURES + ["y"]).reset_index(drop=True)
    return data, FEATURES


def add_leak_feature(data: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    """누수 대조군(점검 ⑤): 타깃 창과 겹치는 cpu[t+1]. 실제 모델에는 절대 넣지 않는다."""
    nxt = df.sort_values(["vm_id", "timestamp"]).assign(
        nxt=lambda d: d.groupby("vm_id", sort=False)["cpu_pct"].shift(-1))[["vm_id", "timestamp", "nxt"]]
    return data[["vm_id", "timestamp"]].merge(nxt, on=["vm_id", "timestamp"], how="left")["nxt"].values
