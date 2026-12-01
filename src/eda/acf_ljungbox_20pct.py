"""vm_all_1250_clean.csv의 CPU usage [%] 데이터 중 앞쪽 20% 구간에 대해
ACF(자기상관함수)를 그리고 Ljung-Box 검정을 수행한다.

Ljung-Box 검정
  귀무가설(H0): 시차 1~L까지 자기상관이 없다 → 백색잡음(white noise)
  대립가설(H1): 적어도 하나의 시차에서 자기상관이 있다
  p-value < 유의수준이면 H0를 기각 → 자기상관 있음 → 과거 값으로 예측할 거리가 있음
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

# ===== 설정 =====
ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "vm_all_1250_clean.csv"
TARGET_COL = "CPU usage [%]"
TIME_COL = "Timestamp [ms]"
ALPHA = 0.05           # 유의수준
RATIO = 0.20           # 사용할 데이터 비율 (20%)
FROM_END = False       # True면 뒤쪽 20%, False면 앞쪽 20%
VM_ID = 11             # None이면 전체 VM을 시간순으로 섞은 시계열, 숫자면 해당 VM만 사용
ACF_LAGS = 350         # ACF 그래프에 그릴 최대 시차
LB_LAGS = [1, 5, 10, 20, 40, 70, 140, 288, 350]   # Ljung-Box 검정을 수행할 시차들
DIFF = False           # True면 1차 차분한 시계열로 검정
SAVE_FIG = ROOT / "figures" / "acf_cpu_usage_20pct.png"

# ===== 데이터 로드 =====
df = pd.read_csv(CSV_PATH)
if VM_ID is not None:
    df = df[df["vm_id"] == VM_ID]

# 시간순 정렬 (같은 시각이면 원래 순서 유지)
df = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)

# ===== 20% 구간 추출 (시간 순서 유지) =====
n = int(len(df) * RATIO)
subset = df.tail(n) if FROM_END else df.head(n)

series = pd.to_numeric(subset[TARGET_COL], errors="coerce").dropna().reset_index(drop=True)
if DIFF:
    series = series.diff().dropna().reset_index(drop=True)

# 값이 전부 같으면(예: 항상 0%) 분산이 0이라 ACF를 계산할 수 없음
if series.nunique() <= 1:
    raise SystemExit(f"값이 모두 {series.iloc[0] if len(series) else '없음'}으로 일정해 ACF/Ljung-Box를 계산할 수 없습니다.")

section = f"{'뒤쪽' if FROM_END else '앞쪽'} {int(RATIO * 100)}%"
label = f"{TARGET_COL}{' (1차 차분)' if DIFF else ''} - {section}" + (
    f", VM {VM_ID}" if VM_ID is not None else ""
)

# ===== ACF 계산 =====
acf_vals, confint = acf(series, nlags=ACF_LAGS, alpha=ALPHA, fft=True)
# 신뢰구간 폭(대략 ±1.96/sqrt(N))보다 큰 시차를 유의한 자기상관으로 판단
half_width = confint[:, 1] - acf_vals
significant_lags = [k for k in range(1, ACF_LAGS + 1) if abs(acf_vals[k]) > half_width[k]]

print("=" * 50)
print(f" ACF 결과 : {label}")
print("=" * 50)
print(f"데이터 개수          : {len(series)} (추출 {n}행 / 원본 {len(df)}행)")
print("시차별 ACF (일부):")
for k in [1, 2, 3, 5, 10, 20, 40, 70, 140, 288, ACF_LAGS]:
    if k <= ACF_LAGS:
        mark = "*" if k in significant_lags else " "
        print(f"  lag {k:>3} : {acf_vals[k]: .4f} {mark}")
print(f"유의한 시차 수       : {len(significant_lags)} / {ACF_LAGS}  (* = {int((1 - ALPHA) * 100)}% 신뢰구간 밖)")

# ===== ACF 그래프 =====
fig, ax = plt.subplots(figsize=(12, 4))
plot_acf(series, lags=ACF_LAGS, alpha=ALPHA, fft=True, ax=ax)
# 그래프 제목은 한글 폰트 깨짐을 피하려고 영문으로 표기
title = f"ACF - {TARGET_COL}{' (diff)' if DIFF else ''} - {'last' if FROM_END else 'first'} {int(RATIO * 100)}%"
if VM_ID is not None:
    title += f", VM {VM_ID}"
ax.set_title(title)
ax.set_xlabel("Lag")
ax.set_ylabel("Autocorrelation")
fig.tight_layout()
fig.savefig(SAVE_FIG, dpi=150)
print(f"ACF 그래프 저장      : {SAVE_FIG.name}")

# ===== Ljung-Box 검정 =====
lb = acorr_ljungbox(series, lags=LB_LAGS, return_df=True)

print()
print("=" * 50)
print(f" Ljung-Box 검정 결과 : {label}")
print("=" * 50)
print(f"{'lag':>5} | {'Q 통계량':>14} | {'p-value':>12} | 판단")
print("-" * 50)
for lag, row in lb.iterrows():
    verdict = "자기상관 있음" if row["lb_pvalue"] < ALPHA else "자기상관 없음"
    print(f"{lag:>5} | {row['lb_stat']:>14.2f} | {row['lb_pvalue']:>12.4g} | {verdict}")
print("-" * 50)

if (lb["lb_pvalue"] < ALPHA).all():
    print(f"모든 시차에서 p-value < {ALPHA} → 귀무가설 기각 → 자기상관 있음")
    print("   → 과거 값으로 현재 값을 예측할 근거가 있음 (시차 회귀 적용 가능)")
elif (lb["lb_pvalue"] >= ALPHA).all():
    print(f"모든 시차에서 p-value >= {ALPHA} → 귀무가설 채택 → 백색잡음에 가까움")
    print("   → 시차 회귀로 예측할 거리가 거의 없음")
else:
    print("시차에 따라 결과가 다름 → 위 표에서 시차별로 확인 필요")

plt.show()
