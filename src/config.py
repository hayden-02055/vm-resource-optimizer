"""경로와 실험 상수. 모든 노트북·스크립트는 여기 값만 참조한다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_INCOMING = ROOT / "data" / "incoming"   # 데이터 담당(전처리 완료본)이 넘겨주는 파일을 여기에 둔다
DATA_INTERIM = ROOT / "data" / "interim"     # 우리가 만든 중간 산출물(표본, 피처 테이블)
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RAW_BITBRAINS = ROOT.parent / "fastStorage" / "2013-8"   # 원본 트레이스(대체 표본 생성용)

SEED = 42
STEP_SEC = 300          # 5분 격자
STEP_TOL_SEC = 30       # 측정 시각 흔들림 허용 폭(원본은 299~303초)
H = 6                   # 예측 지평: 30분 = 6스텝
DAY = 288               # 1일 = 288스텝
SPLIT = (0.70, 0.15, 0.15)
GAP = H                 # 분할 경계에서 버리는 행 수(타깃 창이 다음 구간으로 넘어가지 않게)
SPIKE_PCT = 20.0        # "급증 구간" 판정 기준(타깃 cpu_pct > 20%) — EDA 후 조정

# 공통 스키마(계획서 3절): vm_id, timestamp, cpu_pct, cores, mem, source
REQUIRED_COLS = ["vm_id", "timestamp", "cpu_pct", "source"]
OPTIONAL_COLS = ["cores", "cpu_cap_mhz", "mem_cap_kb", "mem_kb",
                 "disk_r", "disk_w", "net_rx", "net_tx",
                 "imputed", "outlier_flag"]
SOURCES = {"bitbrains", "azure"}
