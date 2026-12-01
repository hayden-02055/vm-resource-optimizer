"""데이터 불러오기: 데이터 담당 전달본(공통 스키마) + 원본 Bitbrains(대체 표본용)."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import STEP_SEC

BITBRAINS_RENAME = {
    "Timestamp [ms]": "ts", "CPU cores": "cores", "CPU capacity provisioned [MHZ]": "cpu_cap_mhz",
    "CPU usage [MHZ]": "cpu_mhz", "CPU usage [%]": "cpu_pct",
    "Memory capacity provisioned [KB]": "mem_cap_kb", "Memory usage [KB]": "mem_kb",
    "Disk read throughput [KB/s]": "disk_r", "Disk write throughput [KB/s]": "disk_w",
    "Network received throughput [KB/s]": "net_rx", "Network transmitted throughput [KB/s]": "net_tx",
}


def load_handoff(path) -> pd.DataFrame:
    """데이터 담당이 넘겨준 파일(.parquet / .csv)을 읽어 vm_id·timestamp 순으로 정렬한다."""
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    df["vm_id"] = df["vm_id"].astype(str)
    if not np.issubdtype(df["timestamp"].dtype, np.datetime64):
        # Bitbrains: 유닉스 초 / Azure: 0초 기준 상대 초 — 둘 다 datetime으로 바꿔 간격 계산을 통일
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s") if np.issubdtype(df["timestamp"].dtype, np.number) \
            else pd.to_datetime(df["timestamp"])
    return df.sort_values(["vm_id", "timestamp"], kind="stable").reset_index(drop=True)


def load_bitbrains_vm(csv_path) -> pd.DataFrame:
    """원본 Bitbrains VM 파일 1개 → 공통 스키마. `Timestamp [ms]`는 이름과 달리 초 단위다."""
    raw = pd.read_csv(csv_path, sep=";", skipinitialspace=True)
    raw.columns = [c.strip() for c in raw.columns]
    df = raw.rename(columns=BITBRAINS_RENAME)
    df["timestamp"] = pd.to_datetime(df.pop("ts"), unit="s")
    df.insert(0, "vm_id", f"bb_{Path(csv_path).stem}")
    df["source"] = "bitbrains"
    return df


def regularize(df: pd.DataFrame, max_gap_steps: int = 3) -> pd.DataFrame:
    """대체 표본용 간단 정규화: 중복 시각 제거 → 행 순서를 5분 1스텝으로 보고,
    7.5분 넘는 공백에만 빈 행을 넣어 짧은 공백(max_gap_steps 이하)만 선형 보간한다.
    ※ 실제 결측·이상치 처리는 데이터 담당 몫. 이 함수는 파이프라인 시험용이다."""
    out = []
    num = df.select_dtypes("number").columns
    for vm, g in df.groupby("vm_id", sort=False):
        g = g.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        gap = g["timestamp"].diff().dt.total_seconds().fillna(STEP_SEC)
        n_ins = (gap / STEP_SEC).round().clip(lower=1).astype(int) - 1
        n_ins[gap <= 1.5 * STEP_SEC] = 0
        idx = np.repeat(np.arange(len(g)), n_ins.values + 1)          # 각 행 앞에 빈 행 n개
        filler = np.concatenate([np.r_[np.ones(k, bool), False] for k in n_ins.values])
        g2 = g.iloc[idx].reset_index(drop=True)
        g2.loc[filler, num] = np.nan
        k_before = np.concatenate([np.r_[np.arange(k, 0, -1), 0] for k in n_ins.values])
        g2["timestamp"] = g2["timestamp"] - pd.to_timedelta(k_before * STEP_SEC, unit="s")
        g2["imputed"] = filler
        g2[num] = g2[num].interpolate(limit=max_gap_steps, limit_area="inside")
        out.append(g2)
    return pd.concat(out, ignore_index=True)
