"""vm_all_1250_clean.csv의 CPU usage [%] 데이터 중 15% 구간에 대해 ADF(Augmented Dickey-Fuller) 검정을 수행한다.

귀무가설(H0): 단위근이 존재한다 → 비정상(non-stationary) 시계열
대립가설(H1): 단위근이 없다     → 정상(stationary) 시계열
p-value < 유의수준이면 H0를 기각 → 정상 시계열로 판단
"""
from pathlib import Path

import pandas as pd
from statsmodels.tsa.stattools import adfuller

# ===== 설정 =====
ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "vm_all_1250_clean.csv"
TARGET_COL = "CPU usage [%]"
ALPHA = 0.05          # 유의수준
AUTOLAG = "AIC"       # 시차(lag) 자동 선택 기준: "AIC", "BIC", "t-stat", None
REGRESSION = "c"      # "c": 상수항, "ct": 상수항+추세, "ctt": 상수항+2차추세, "n": 없음
RATIO = 0.15          # 사용할 데이터 비율 (15%)
FROM_END = False      # True면 뒤쪽 15%, False면 앞쪽 15%

# ===== 데이터 로드 =====
df = pd.read_csv(CSV_PATH)

# 시간 컬럼 자동 탐색 후 시간순 정렬 (timestamp / time / date 등이 이름에 들어간 컬럼)
time_col = next(
    (c for c in df.columns if any(k in c.lower() for k in ("timestamp", "time", "date"))),
    None,
)
if time_col is not None:
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.sort_values(time_col).reset_index(drop=True)

# ===== 15% 구간 추출 (시간 순서 유지) =====
n = int(len(df) * RATIO)
subset = df.tail(n) if FROM_END else df.head(n)

series = pd.to_numeric(subset[TARGET_COL], errors="coerce").dropna()

# ===== ADF 검정 =====
adf_stat, p_value, used_lag, n_obs, crit_values, ic_best = adfuller(
    series, autolag=AUTOLAG, regression=REGRESSION
)

# ===== 결과 출력 =====
print("=" * 50)
print(f" ADF 검정 결과 : {TARGET_COL} ({'뒤쪽' if FROM_END else '앞쪽'} {int(RATIO * 100)}%)")
print("=" * 50)
print(f"데이터 개수          : {len(series)} (추출 {n}행 / 원본 {len(df)}행)")
print(f"ADF 통계량           : {adf_stat:.4f}")
print(f"p-value              : {p_value:.6f}")
print(f"사용된 시차(lag)     : {used_lag}")
print(f"관측치 수            : {n_obs}")
print("임계값(Critical Values):")
for level, value in crit_values.items():
    print(f"  {level:>4} : {value:.4f}")
print("-" * 50)

if p_value < ALPHA:
    print(f"p-value({p_value:.4f}) < {ALPHA} → 귀무가설 기각 → 정상(stationary) 시계열")
else:
    print(f"p-value({p_value:.4f}) >= {ALPHA} → 귀무가설 채택 → 비정상(non-stationary) 시계열")
    print("   → 차분(diff) 등을 통해 정상화가 필요할 수 있음")


# ===== KPSS 검정 =====
# 귀무가설(H0): 정상(stationary) 시계열 (ADF와 반대!)
# 대립가설(H1): 단위근이 존재 → 비정상(non-stationary) 시계열
# p-value < 유의수준이면 H0를 기각 → 비정상 시계열로 판단
import warnings

from statsmodels.tsa.stattools import kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

KPSS_REGRESSION = "c"   # "c": 수준 정상성, "ct": 추세 정상성
KPSS_NLAGS = "auto"     # 시차 자동 선택

# KPSS p-value는 표에서 보간하므로 0.01~0.1 범위 밖이면 경계값으로 잘리고 경고가 뜸
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", InterpolationWarning)
    kpss_stat, kpss_p, kpss_lag, kpss_crit = kpss(
        series, regression=KPSS_REGRESSION, nlags=KPSS_NLAGS
    )
p_clipped = any(issubclass(w.category, InterpolationWarning) for w in caught)

print()
print("=" * 50)
print(f" KPSS 검정 결과 : {TARGET_COL} ({'뒤쪽' if FROM_END else '앞쪽'} {int(RATIO * 100)}%)")
print("=" * 50)
print(f"KPSS 통계량          : {kpss_stat:.4f}")
print(f"p-value              : {kpss_p:.6f}" + ("  (표 범위 밖 → 경계값)" if p_clipped else ""))
print(f"사용된 시차(lag)     : {kpss_lag}")
print("임계값(Critical Values):")
for level, value in kpss_crit.items():
    print(f"  {level:>4} : {value:.4f}")
print("-" * 50)

if kpss_p < ALPHA:
    print(f"p-value({kpss_p:.4f}) < {ALPHA} → 귀무가설 기각 → 비정상(non-stationary) 시계열")
else:
    print(f"p-value({kpss_p:.4f}) >= {ALPHA} → 귀무가설 채택 → 정상(stationary) 시계열")


# ===== ADF + KPSS 종합 판단 =====
adf_stationary = p_value < ALPHA
kpss_stationary = kpss_p >= ALPHA

print()
print("=" * 50)
print(" ADF + KPSS 종합 판단")
print("=" * 50)
if adf_stationary and kpss_stationary:
    print("ADF: 정상 / KPSS: 정상 → 정상 시계열")
elif not adf_stationary and not kpss_stationary:
    print("ADF: 비정상 / KPSS: 비정상 → 비정상 시계열 (차분 필요)")
elif not adf_stationary and kpss_stationary:
    print("ADF: 비정상 / KPSS: 정상 → 추세 정상(trend-stationary) 가능성 (추세 제거 고려)")
else:
    print("ADF: 정상 / KPSS: 비정상 → 차분 정상(difference-stationary) 가능성 (차분 고려)")
