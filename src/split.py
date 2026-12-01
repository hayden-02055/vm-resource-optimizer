"""시간순 분할과 여러 VM이 섞인 데이터용 시계열 교차검증.

주의: sklearn TimeSeriesSplit은 '행 순서 = 시간 순서'를 가정한다. VM을 이어 붙인 데이터에 그대로 쓰면
VM 단위로 잘려서 미래 구간으로 학습하게 된다. 여러 VM을 합쳐 학습할 때는 panel_tscv()를 쓴다.
"""
import numpy as np
import pandas as pd

from .config import GAP, SPLIT


def time_split(data: pd.DataFrame, ratios=SPLIT, gap: int = GAP, mode: str = "per_vm") -> pd.Series:
    """각 행에 'train' / 'val' / 'test' / 'gap' 라벨을 붙인다.
    mode='per_vm' : VM마다 자기 기간의 70/15/15 (계획서 기본, Azure처럼 시각이 상대값일 때 필수)
    mode='global' : 모든 VM에 같은 달력 시각 경계 (Bitbrains끼리 합칠 때 VM 간 같은 시기 정보 공유를 막음)"""
    a, b = ratios[0], ratios[0] + ratios[1]
    if mode == "per_vm":
        n = data.groupby("vm_id", sort=False)["step"].transform("size")
        pos = data.groupby("vm_id", sort=False).cumcount()
        i_tr, i_va = (n * a).astype(int), (n * b).astype(int)
    elif mode == "global":
        t = np.sort(data["timestamp"].unique())
        pos = data["timestamp"].map({v: k for k, v in enumerate(t)})
        i_tr, i_va = int(len(t) * a), int(len(t) * b)
    else:
        raise ValueError(mode)
    lab = np.select([pos < i_tr - gap, (pos >= i_tr) & (pos < i_va - gap), pos >= i_va],
                    ["train", "val", "test"], default="gap")
    return pd.Series(lab, index=data.index, name="split")


def panel_tscv(time_key: pd.Series, n_splits: int = 5, gap: int = GAP):
    """여러 VM 데이터용 확장 윈도 CV. time_key(예: step 또는 timestamp)의 고유값을 시간순으로 나눠
    fold마다 (학습 위치, 검증 위치) 배열을 돌려준다. GridSearchCV(cv=list(panel_tscv(...)))로 쓴다."""
    keys = np.sort(time_key.unique())
    rank = time_key.map({v: k for k, v in enumerate(keys)}).to_numpy()
    edges = np.linspace(0, len(keys), n_splits + 2).astype(int)
    for k in range(1, n_splits + 1):
        tr = np.where(rank < edges[k] - gap)[0]
        va = np.where((rank >= edges[k]) & (rank < edges[k + 1]))[0]
        yield tr, va


def check_split_boundaries(data: pd.DataFrame, split: pd.Series, gap: int = GAP) -> pd.DataFrame:
    """누수 점검 ②: 각 VM에서 학습 마지막 행과 검증 첫 행(검증↔평가도) 사이가 gap 스텝 이상인지."""
    rows = []
    for vm, g in data.assign(split=split).groupby("vm_id", sort=False):
        s = g.groupby("split")["step"].agg(["min", "max"])
        for a, b in (("train", "val"), ("val", "test")):
            if a in s.index and b in s.index:
                rows.append({"vm_id": vm, "경계": f"{a}→{b}", "간격(스텝)": s.loc[b, "min"] - s.loc[a, "max"]})
    out = pd.DataFrame(rows)
    out["통과"] = out["간격(스텝)"] > gap
    return out
