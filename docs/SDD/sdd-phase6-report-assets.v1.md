# SDD — Phase 6a: 보고서 재료 (그림·표·신뢰구간·피처 중요도)

```yaml
artifact:
  type: sdd
  version: 1
  task: phase6-report-assets
  date: 2026-12-08
  status: confirmed        # 2026-12-08 사용자 확인

based_on:
  roadmap: Phase 6 (첫 슬라이스. 보고서 문서 작성은 6b로 분리, 로드맵 미등재)
  reference:
    - docs/SDD/sdd-phase1-dataset.v1.md            # 데이터셋, 피처 38개, 분할 상수
    - docs/SDD/sdd-phase2-baselines.v1.md          # 지표, 부하 그룹
    - docs/SDD/sdd-phase3-models.v1.md             # 모델 파일, 피처 중요도를 Phase 6로 이연
    - docs/SDD/sdd-phase4-evaluate.v1.md           # 평가 결과, 부트스트랩·승률을 Phase 6로 이연
    - roadmap.md
    - PROGRESS.md
  implementation:
    - src/ml/dataset.py
    - src/ml/metrics.py
    - src/ml/models.py
    - src/ml/evaluate.py

decisions_carried_in:
  - 평가 구간은 2026-12-08에 한 번 열었고 잠겼다. 다시 열지 않는다 (Phase 4 결정 A, 잠금 파일)
  - VM 부트스트랩 신뢰구간과 VM 승률은 eval_per_vm.csv로 계산한다 (Phase 4 SDD §9 미결)
  - 피처 중요도는 Phase 6에서 만든다 (Phase 3 SDD §2·§9 미결)
  - EDA 그림은 학습 구간으로 그린다 (roadmap Phase 6)
  - 팀원의 평가 구간 개봉 여부는 unknown (Phase 4 결정 D)
```

## 1. 목적

**이 단계가 끝나면, 보고서에 들어갈 그림 5개, 표 7개를 담은 `tables.md`, VM 부트스트랩 신뢰구간과 피처 묶음 중요도 CSV가 `results/ml_v1/report/`에 생긴다. 모두 스크립트 하나로 다시 만들 수 있다.**

보고서 문서(형식·분량·문장)는 이 단계에 포함하지 않는다(결정 A).

## 2. 범위

### 포함

| 경로 | 내용 |
|---|---|
| `src/ml/report.py` | 입력 검사, 부트스트랩, 피처 묶음 순열 중요도, EDA 집계, 그림, 표, CLI |
| `tests/test_ml_report.py` | §7의 T31–T39 |
| `results/ml_v1/report/fig1_vm_load_hist.png` … `fig5_feature_importance.png` | §5.4의 그림 5개 |
| `results/ml_v1/report/bootstrap_eval.csv` | 평가 구간 VM 부트스트랩 신뢰구간, VM 승률 |
| `results/ml_v1/report/feature_importance.csv` | 검증 구간 표본의 피처 묶음 순열 중요도 |
| `results/ml_v1/report/tables.md` | §5.5의 표 7개 (Markdown) |
| `results/ml_v1/report/report_summary.json` | 입력 체크섬, 파라미터, 검사 결과, 버전, 경과 시간 |

### 포함하지 않음

| 항목 | 이유 / 언제 |
|---|---|
| 보고서 문서, 발표 자료 | 결정 A. 과제 요구사항 확인 후 6b |
| B\*(VM별 최강 규칙) | roadmap "줄일 수 있는 것" 2번. 6b 이후 시간이 남으면 (§9) |
| 급증 구간(`y > 10`) MAE | 평가 구간은 행 단위 결과를 저장하지 않아 다시 열어야 함. 평가 구간에서는 하지 않는다 (§9) |
| SHAP | 설치되어 있지 않음. 새 의존성 (§6 조건 7) |
| 모델 재학습, 튜닝, 분위수 회귀 | Phase 5(선택) |
| Phase 1~4 코드·결과 수정 | §6 조건 1 |

## 3. 선행 Phase 보정

없음. 선행 모듈은 불러 쓰기만 한다. 모델 파일은 Phase 4의 `load_models`(`__main__.LinearDesign` 보정 포함)로 읽는다.

## 4. 설계 판단

### 결정 A ⭐ Phase 6를 6a(재료)와 6b(문서)로 나눈다

| 선택지 | 판단 |
|---|---|
| **(a) 6a 재료 생성 → 6b 문서 작성 (채택)** | 재료는 과제 형식과 무관하게 필요하고, 코드·테스트로 검증할 수 있다. 문서는 형식이 정해진 뒤 쓴다 |
| (b) 한 SDD로 재료와 문서를 같이 | 과제 형식(분량, docx·pptx 여부)이 미확인이라 문서 쪽 완료 판정을 쓸 수 없다. SDD 1개 = 커밋 1개 원칙에도 맞지 않는다 |

### 결정 B ⭐ 부트스트랩은 VM 단위 대응 표본

```
입력: eval_per_vm.csv (VM별 n_rows, mae; 모델 7개)
1. VM 1,049개 × 모델 7개 행렬로 바꾼다 (VM마다 모델 7개가 모두 있고 n_rows가 같아야 함)
2. rng = np.random.default_rng(BOOT_SEED)
   idx = rng.integers(0, n_vm, size=(BOOT_B, n_vm))        # 모든 모델에 같은 VM 표본 (대응)
3. 표본마다 모델별 행 가중 MAE = Σ n_i·mae_i / Σ n_i (중복 뽑힌 VM은 중복 계산)
   개선율 = 1 − MAE_model / MAE_B1
4. 신뢰구간 = np.percentile(개선율, [2.5, 97.5]) (기본 linear 방식)
5. 점 추정치는 표본 전체(재추출 없음) 값. eval.csv의 MAE와 1e-9 이내로 같아야 한다
6. VM 승률 = mae_model < mae_B1인 VM 비율, 동률 비율은 따로 기록
```

| 선택지 | 판단 |
|---|---|
| **VM 단위 (채택)** | VM 안의 행끼리는 상관이 커서 독립 단위로 볼 수 없다. `eval_per_vm.csv`만으로 계산되어 평가 구간을 다시 열지 않는다 |
| 행 단위 | 같은 VM 행의 상관을 무시해 신뢰구간이 지나치게 좁아진다 |
| 시간 블록 | 행 단위 평가 결과가 필요해 평가 구간을 다시 열어야 한다 |

한계: 모든 VM이 같은 4.5일(09-07~09-11)을 공유하므로 기간이 달라질 때의 변동은 이 구간에 반영되지 않는다. 6b 보고서의 한계 절에 적는다.

### 결정 C ⭐ 피처 중요도는 피처 묶음 순열 중요도 (검증 구간 표본)

```
입력: Phase 1 데이터셋의 split == "val" 행 (1,357,194행), 모델 파일(체크섬 고정)
1. rng = np.random.default_rng(PERM_SEED)
   표본 = rng.choice(len(val), size=min(PERM_SAMPLE, len(val)), replace=False)를 정렬한 행
2. 기준 MAE = 표본에서 predict(models, 표본)의 모델별 MAE
3. FEATURE_GROUPS 순서대로, 묶음마다 PERM_REPEATS번:
     perm = rng.permutation(len(표본))
     묶음의 모든 열에 같은 perm을 적용(묶음 안의 열 관계 유지) → 예측 → 모델별 MAE
     ΔMAE = MAE_섞음 − 기준 MAE
4. 모델·묶음별 ΔMAE 평균과 표준편차(ddof=0)를 기록한다
```

| 선택지 | 판단 |
|---|---|
| **묶음 단위 순열, 검증 구간 (채택)** | `cpu_lag_0`와 `cpu_max_6`처럼 상관이 높은 피처는 하나만 섞으면 서로 대신해서 중요도가 작게 나온다. 묶음으로 섞으면 "어떤 종류의 정보가 필요한가"를 볼 수 있다 |
| 피처 하나씩 순열 | 위 이유로 해석이 어렵다 |
| HGB 내장 중요도 | `HistGradientBoostingRegressor`에는 `feature_importances_`가 없다 (scikit-learn 1.8.0에서 확인) |
| SHAP | 설치되어 있지 않다. 새 의존성 |
| 평가 구간에서 계산 | 평가 구간을 다시 열어야 한다 |

LAD 계수표(`lad_coefficients.csv`)는 그대로 표 6에 싣는다. 순열 중요도와 함께 보면 선형 모델의 해석이 보완된다.

### 결정 D 그림 글자는 영어

| 선택지 | 판단 |
|---|---|
| **영어, matplotlib 기본 글꼴 (채택)** | 어느 PC에서 다시 만들어도 글자가 깨지지 않는다. 모델 이름(B1, LAD, HGB)과 단위는 원래 영어다 |
| 한글 + `AppleGothic` | 이 PC에는 있지만 팀원 PC(글꼴 미확인)에서는 글자가 네모로 깨질 수 있다 |

6b에서 보고서 형식이 정해진 뒤 한글이 필요하면 이 결정을 개정한다(§9).

### 결정 E 표는 Markdown 파일 하나

보고서 형식이 정해지지 않았으므로 어느 형식(docx, pptx, hwp, Markdown)에도 옮기기 쉬운 Markdown 표로 만든다. 수치의 원본은 CSV·JSON이고 `tables.md`는 그것을 서식만 바꿔 모은 것이다.

## 5. 구성 요소

### 5.1 상수 (`src/ml/report.py`)

```python
OUT_DIR: Path = DEFAULT_RESULTS / "report"
BOOT_B: int = 2000
BOOT_SEED: int = 42
CI_LEVEL: float = 0.95
PERM_SAMPLE: int = 200_000
PERM_REPEATS: int = 3
PERM_SEED: int = 42
CONSISTENCY_TOL: float = 1e-9
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "cpu_recent":   cpu_lag_0 … cpu_lag_11, cpu_max_6          # 13
    "cpu_window":   cpu_max_36, cpu_max_288, cpu_mean_36, cpu_mean_288   # 4
    "seasonal":     y_lag_288, y_lag_576, y_lag_2016, y_med7   # 4
    "memory":       mem_log_0, mem_log_mean_6                  # 2
    "disk":         disk_r_log_0, disk_r_log_mean_6, disk_w_log_0, disk_w_log_mean_6   # 4
    "network":      net_rx_log_0, net_rx_log_mean_6, net_tx_log_0, net_tx_log_mean_6   # 4
    "calendar":     hour_sin, hour_cos, dow                    # 3
    "vm_stats":     vm_cores, vm_cpu_mean, vm_cpu_std, vm_cpu_p99   # 4
}                                                              # 합계 38 = FEATURES
FIGURES: tuple[str, ...] = (
    "fig1_vm_load_hist.png", "fig2_hourly_pattern.png", "fig3_mae_val_eval.png",
    "fig4_improvement_by_group.png", "fig5_feature_importance.png",
)
```

가져다 쓰는 것: `ml.dataset`의 `DEFAULT_OUT`, `DEFAULT_RESULTS`, `FEATURES`, `CUT1`, `CUT2`, `content_sha256`, `_atomic_write` / `ml.metrics`의 `LOAD_LABELS`, `load_group` / `ml.models`의 `DEFAULT_MODELS_OUT` / `ml.evaluate`의 `LOCK_NAME`, `ORDER`, `MODEL_NAMES`, `PHASE1_CONTENT_SHA256`, `MODELS_FILE_SHA256`, `load_models`, `predict`.

### 5.2 공개 인터페이스

```python
def per_vm_matrix(per_vm: pd.DataFrame, order: Sequence[str] = ORDER
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """per_vm 컬럼: vm_id, model, n_rows, mae.
    반환: (vm_ids 오름차순, weights[n_vm] = n_rows, mae[n_vm, len(order)]).
    어떤 VM에 order의 모델이 하나라도 없거나, VM 안에서 모델마다 n_rows가 다르면 ValueError."""

def weighted_mae(per_vm: pd.DataFrame, order: Sequence[str] = ORDER) -> pd.Series:
    """index = order, 값 = Σ n_rows·mae / Σ n_rows."""

def bootstrap_ci(per_vm: pd.DataFrame, ref: str = "B1", b: int = BOOT_B,
                 seed: int = BOOT_SEED, level: float = CI_LEVEL,
                 order: Sequence[str] = ORDER) -> pd.DataFrame:
    """결정 B. 행 순서 = order에서 ref를 뺀 순서.
    컬럼: model, n_vms, mae, improvement_vs_ref, ci_low, ci_high, vm_win_rate, vm_tie_rate."""

def vm_load_table(df: pd.DataFrame) -> pd.DataFrame:
    """split == "train" 행의 VM별 vm_cpu_mean. 컬럼: vm_id, vm_cpu_mean, load_group."""

def hourly_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """split == "train" 행만. hour = int(ts % 86400 // 3600) (UTC, Phase 1 hour_sin/cos와 같은 기준).
    평일 = dow <= 4, 주말 = dow >= 5. 컬럼: hour(0..23), weekday_mean_y, weekend_mean_y."""

def permutation_importance_groups(
        df: pd.DataFrame,
        predict_fn: Callable[[pd.DataFrame], dict[str, np.ndarray]],
        y_col: str = "y",
        groups: Mapping[str, Sequence[str]] = FEATURE_GROUPS,
        n_sample: int = PERM_SAMPLE, repeats: int = PERM_REPEATS,
        seed: int = PERM_SEED) -> pd.DataFrame:
    """결정 C. df는 평가 대상 행(실행 시 split == "val"). 행 순서 = groups 순서 × predict_fn의 모델 순서.
    컬럼: group, model, n_features, n_rows, base_mae, delta_mae_mean, delta_mae_std."""

def md_table(df: pd.DataFrame) -> str:
    """값은 이미 서식을 입힌 문자열. 출력 예: "| a | b |\\n|---|---|\\n| 1 | x |\\n"."""

def build_tables(results_dir: Path, boot: pd.DataFrame, importance: pd.DataFrame) -> str:
    """§5.5의 표 7개를 순서대로 이어 붙인 tables.md 내용. results_dir의 결과 파일을 읽는다.
    boot = bootstrap_ci 결과, importance = permutation_importance_groups 결과.
    실행 시각·경과 시간을 넣지 않는다."""

def main(argv: list[str] | None = None) -> int:
    """CLI. 종료 코드: 0 성공, 1 입력 오류(파일 없음·체크섬 불일치), 2 잠금 파일 없음,
    3 eval_per_vm.csv와 eval.csv 불일치."""
```

### 5.3 실행 순서와 CLI

```
python3 src/ml/report.py [--dataset PATH] [--results-dir PATH] [--models PATH] [--out-dir PATH]
  기본값: DEFAULT_OUT, DEFAULT_RESULTS, DEFAULT_MODELS_OUT, DEFAULT_RESULTS / "report"

1. results-dir/EVALUATION_OPENED.lock이 없으면 종료 코드 2 (다른 파일을 읽지 않고 out-dir도 만들지 않음)
2. 필요한 결과 파일이 모두 있는지 확인 (없으면 1):
   dataset_summary.json, crosscheck.json, excluded_vms.csv, lad_coefficients.csv,
   models_val.csv, models_val_by_load_group.csv, eval.csv, eval_by_load_group.csv,
   eval_per_vm.csv, eval_summary.json
3. weighted_mae(eval_per_vm)와 eval.csv의 mae 차이가 모든 모델에서 1e-9 이하,
   VM별 n_rows 합이 eval.csv의 n_rows와 같은지 확인 (다르면 3)
4. bootstrap_ci(eval_per_vm)
5. 데이터셋 읽기 → content_sha256 == PHASE1_CONTENT_SHA256 (다르면 1)
6. vm_load_table, hourly_pattern (학습 행)
7. load_models(models, MODELS_FILE_SHA256) (ValueError면 1)
   → permutation_importance_groups(val 행, lambda d: predict(models, d))
8. 그림 5개, bootstrap_eval.csv, feature_importance.csv, tables.md, report_summary.json 작성 (_atomic_write)
```

### 5.4 그림

공통: `matplotlib.use("Agg")`, `figsize=(8, 4.5)`, `dpi=150`, `savefig(..., metadata={"Software": None})`, 글자는 영어(결정 D), 기본 글꼴.

| 파일 | 데이터 | 내용 |
|---|---|---|
| `fig1_vm_load_hist.png` | `vm_load_table` (학습 VM 1,153개) | `vm_cpu_mean`을 `[0.01, 100]`로 자른 뒤 `np.logspace(-2, 2, 41)` 구간 히스토그램, x축 로그. x = 1, 5, 20에 세로 점선. 범례에 부하 그룹별 VM 수. x: "VM mean CPU usage, training period (%)", y: "VMs" |
| `fig2_hourly_pattern.png` | `hourly_pattern` | 시각별 평균 `y` 선 2개(weekday, weekend). x: "hour of day (UTC)", y: "mean of next-30-min max CPU (%)" |
| `fig3_mae_val_eval.png` | `models_val.csv`, `eval.csv` | `ORDER` 순서로 모델마다 막대 2개(validation, evaluation). 막대 위에 MAE(소수 둘째 자리). y: "MAE (CPU %p)" |
| `fig4_improvement_by_group.png` | `models_val_by_load_group.csv`, `eval_by_load_group.csv` | x = `LOAD_LABELS`, 그룹마다 막대 4개(LAD val, LAD eval, HGB val, HGB eval) = `improvement_vs_ref × 100`. y = 0에 가로선. y: "improvement vs B1 (%)" |
| `fig5_feature_importance.png` | `feature_importance.csv` | 가로 막대. 세로축 = `FEATURE_GROUPS` 순서, 묶음마다 HGB와 LAD의 `delta_mae_mean`. x: "MAE increase when permuted (validation sample)" |

### 5.5 `tables.md`

서식: MAE·RMSE는 소수 넷째 자리, 비율·개선율은 백분율 소수 첫째 자리(개선율은 부호 포함, 예 `+16.7%`), 신뢰구간은 `[+a%, +b%]`. 표마다 `### 표 N. 제목`과 출처 파일 한 줄.

| 표 | 제목 | 출처 | 열 |
|---|---|---|---|
| 1 | 데이터 분할 | `dataset_summary.json`, `eval_summary.json`, `CUT1`·`CUT2` | 구간, 기준(UTC), 행 수, VM 수 |
| 2 | 전체 결과 | `models_val.csv`, `eval.csv` | 모델, 검증 MAE, 검증 개선율, 평가 MAE, 평가 개선율, 평가 RMSE, 평가 과소 예측 비율, 평가 VM 중앙값 MAE |
| 3 | 부하 그룹별 결과 | `eval_by_load_group.csv`, `models_val_by_load_group.csv` | 그룹, 평가 VM 수, 평가 MAE(B1·LAD·HGB), 평가 개선율(LAD·HGB), 검증 개선율(LAD·HGB) |
| 4 | VM 부트스트랩 신뢰구간 (평가) | `bootstrap_eval.csv` | 모델, VM 수, MAE, 개선율, 95% 신뢰구간, VM 승률, VM 동률 비율 |
| 5 | 피처 묶음 순열 중요도 (검증 표본) | `feature_importance.csv` | 묶음, 피처 수, HGB ΔMAE(평균 ± 표준편차), LAD ΔMAE, Ridge ΔMAE |
| 6 | LAD 계수 상위 10 (표준화 단위) | `lad_coefficients.csv` | 항, 계수. `intercept` 제외, 절댓값 내림차순 10개 |
| 7 | 한계 관련 수치 | `crosscheck.json`, `dataset_summary.json`, `eval_summary.json` | 항목, 값: B1 검증 MAE(우리·팀원·상대 차이), 제외 VM 수(사유별), 빈 슬롯 수, 계절 피처 시각 어긋남 분위수(`lag_288`, `lag_2016`), 평가 일별 VM 수, 팀원 개봉 여부, 평가 개봉 시각 |

### 5.6 `report_summary.json`

```
inputs:   dataset_content_sha256, models_file_sha256, eval_per_vm_sha256(파일 SHA-256)
params:   boot_b, boot_seed, ci_level, perm_sample, perm_repeats, perm_seed
checks:   eval_weighted_mae_max_abs_diff, n_vms_bootstrap, n_perm_rows
files:    out-dir에 쓴 파일 이름 목록
versions: python, numpy, pandas, matplotlib, sklearn
elapsed_sec
```

## 6. 기술적 비변경 조건

| # | 조건 | 사유 |
|---|---|---|
| 1 | Phase 1~4 코드·테스트와 `results/ml_v1/` 바로 아래 파일(잠금 파일 포함)을 수정하지 않는다 | 평가 구간을 이미 열었다. 결과가 바뀌면 사전 등록 판정의 근거가 사라진다 |
| 2 | 원본 CSV를 읽지 않고, 평가 구간 행을 다시 만들거나 예측하지 않는다 | Phase 4 결정 A: 평가 구간은 한 번만 연다. 평가 수치는 `eval*.csv`에서만 가져온다 |
| 3 | 모델을 학습하지 않는다(`.fit(` 호출 없음) | 보고서는 체크섬이 고정된 Phase 3 모델을 설명한다 |
| 4 | EDA 그림(fig1, fig2)은 `split == "train"` 행만 쓴다 | roadmap Phase 6 "학습 구간 탐색적 분석" |
| 5 | §5.1의 부트스트랩·중요도 파라미터를 결과를 본 뒤 바꾸지 않는다 | 신뢰구간과 중요도를 보기 좋게 고르는 것을 막는다 |
| 6 | `tables.md`와 CSV의 수치를 손으로 고치지 않는다 | 보고서 수치의 출처를 코드로 추적하기 위함 |
| 7 | 새 패키지를 추가하지 않는다 | 실행 환경 고정(Phase 1 SDD). matplotlib은 roadmap Phase 6 외부 의존에 있고 설치되어 있다 |
| 8 | `tables.md`와 CSV에 실행 시각·경과 시간을 넣지 않는다 | 재실행 바이트 동일 검사(완료 판정 7) |

## 7. 테스트 전략

`tests/test_ml_report.py`. 실제 데이터셋·모델 파일을 읽지 않고 작은 합성 데이터만 쓴다(실데이터 확인은 §8).

| ID | 대상 | 확인 내용 |
|---|---|---|
| T31 | `per_vm_matrix`, `weighted_mae` | VM 2개(n=1, mae=1 / n=3, mae=3) → 2.5. 모델이 빠진 VM, VM 안에서 n_rows가 다른 경우 ValueError |
| T32 | `bootstrap_ci` | 모든 VM에서 모델 = 기준 → 개선율 0, 신뢰구간 [0, 0], 승률 0, 동률 1 |
| T33 | `bootstrap_ci` | 같은 시드 두 번 → 결과 동일. 다른 시드 → 신뢰구간이 다름. 점 추정치 = 손으로 계산한 행 가중 MAE 비율 |
| T34 | `bootstrap_ci` | VM 3개(모델이 작음·같음·큼) → 승률 1/3, 동률 1/3 |
| T35 | `hourly_pattern` | val 행의 y를 바꿔도 결과가 같다. ts = 5·3600 + 10 → hour 5. dow 5 → weekend 열 |
| T36 | `FEATURE_GROUPS` | 묶음 8개, 모든 피처를 합치면 `FEATURES`와 같은 집합이고 중복이 없다 |
| T37 | `permutation_importance_groups` | 합성 데이터 y = 2·cpu_lag_0, predict_fn이 cpu_lag_0만 사용 → 기준 MAE 0, `cpu_recent` ΔMAE > 0, 나머지 묶음 ΔMAE = 0. 같은 시드 → 결과 동일. n_sample > 행 수 → 모든 행 사용 |
| T38 | `main` | 잠금 파일이 없는 results-dir → 종료 코드 2, out-dir가 생기지 않는다 |
| T39 | `md_table` | 1행 2열 예제의 출력 문자열이 정확히 일치 |

범위 제한: 그림의 픽셀 내용은 테스트하지 않는다(파일 생성만 §8에서 확인).

## 8. 완료 판정

- [ ] 1. `python3 -m pytest -q` 실패 0 (기존 66개 + T31–T39 = 75개)
- [ ] 2. `ruff check src/ml tests/test_ml_report.py` 위반 0
- [ ] 3. `python3 src/ml/report.py` 종료 코드 0
- [ ] 4. `python3 -c "import os;print(sorted(os.listdir('results/ml_v1/report')))"` 출력이 그림 5개 + `bootstrap_eval.csv`, `feature_importance.csv`, `report_summary.json`, `tables.md` (9개)
- [ ] 5. `python3 -c "import pandas as pd;b=pd.read_csv('results/ml_v1/report/bootstrap_eval.csv');print(len(b),b.n_vms.unique().tolist(),bool(((b.ci_low<=b.improvement_vs_ref)&(b.improvement_vs_ref<=b.ci_high)).all()))"` 출력 `6 [1049] True`
- [ ] 6. `python3 -c "import pandas as pd;print(len(pd.read_csv('results/ml_v1/report/feature_importance.csv')))"` 출력 `24` (묶음 8 × 모델 3)
- [ ] 7. `shasum -a 256 results/ml_v1/report/bootstrap_eval.csv results/ml_v1/report/feature_importance.csv results/ml_v1/report/tables.md > /tmp/p6a.sha && python3 src/ml/report.py && shasum -a 256 -c /tmp/p6a.sha` 세 파일 모두 `OK` (재실행 바이트 동일)
- [ ] 8. `grep -nE "open_eval|read_raw|DEFAULT_INPUT|\.fit\(" src/ml/report.py` 출력 없음
- [ ] 9. `git diff --stat HEAD~1 -- src/ml/dataset.py src/ml/baselines.py src/ml/metrics.py src/ml/models.py src/ml/evaluate.py tests/test_ml_dataset.py tests/test_ml_baselines.py tests/test_ml_models.py tests/test_ml_evaluate.py results/ml_v1/*.csv results/ml_v1/*.json results/ml_v1/EVALUATION_OPENED.lock` 출력 없음 (Phase 6a를 커밋 1개로 올린 뒤 확인)

roadmap Phase 6에는 완료 판정이 없다. 6a의 판정은 위 9개로 정하고, 보고서 문서의 판정은 6b SDD에서 정한다.

## 9. 미결 사항

| 항목 | 언제 | 비고 |
|---|---|---|
| 과제 요구사항(보고서 형식·분량, 발표 여부, 비교 모델 수) | 6b SDD 작성 전 | 사용자 확인. 6a는 이것과 무관하게 진행 |
| 팀원이 평가 구간을 열었는지 | 6b(보고서 한계 절) 작성 전 | 지금은 표 7에 `unknown` 그대로 |
| 그림 글자 한글화 | 6b에서 형식이 정해진 뒤 | 결정 D 개정 대상 |
| 한계 서술: 09-07 04시 공통 측정 공백, 기간 변동이 신뢰구간에 반영되지 않음 | 6b | 출처: Phase 1 SDD 결정 A 근거, 이 SDD 결정 B |
| B\*(VM별 최강 규칙) | 6b 이후, 시간이 남으면 | 검증·평가 VM별 결과 파일로 평가 구간을 다시 열지 않고 계산 가능 |
| 급증 구간(`y > 10`) MAE | 시간이 남으면, 검증 구간만 | 평가 구간에서는 다시 열어야 하므로 하지 않는다 |

### 선행 미결과의 관계

- Phase 4 SDD §9 "VM 부트스트랩 신뢰구간, VM 승률 → Phase 6": 이 SDD 결정 B로 해소.
- Phase 3 SDD §9 "피처 중요도 → Phase 6": 이 SDD 결정 C로 해소.
- PROGRESS 미결 "과제 요구사항 — Phase 6 SDD 전에 확인": 6a는 형식과 무관해 먼저 진행하고, 확인은 6b 전으로 미룬다.

## 10. 다음 슬라이스 미리보기

- **Phase 6b (보고서 문서)**: 과제 요구사항을 확인한 뒤 SDD를 쓴다. `tables.md`와 그림을 그대로 가져다 쓰고, 수치를 문서에서 다시 계산하지 않는다.
- **Phase 5 (선택)**: 6a와 독립. 평가 구간을 이미 열었으므로 여기서 만든 모델의 평가 결과는 독립 확인이 아님을 명시한다.
