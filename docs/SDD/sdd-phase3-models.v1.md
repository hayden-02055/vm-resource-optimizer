# SDD — Phase 3: 회귀 모델 학습과 검증 구간 비교 (1차 검증)

```yaml
artifact:
  type: sdd
  version: 1
  task: phase3-models
  date: 2026-12-08
  status: confirmed        # 2026-12-08 사용자 확인

based_on:
  roadmap: Phase 3
  reference:
    - docs/SDD/sdd-phase1-dataset.v1.md            # 입력 테이블, 피처 38개
    - docs/SDD/sdd-phase2-baselines.v1.md          # 기준선, 비교 행 마스크, 지표
    - roadmap.md
    - data/GWA_T12_ML적합성_검증계획_v1.1.md        # §6 M1(LAD)·HGB 정의, §7 G3③ 타깃 섞기 검사
  implementation:
    - src/ml/dataset.py
    - src/ml/baselines.py
    - src/ml/metrics.py

decisions_carried_in:
  - 모델은 LAD 선형 회귀(IRLS), Ridge(참고), HistGradientBoosting(절대 오차). 랜덤포레스트 제외 (사용자 확인 2026-12-07, roadmap "줄일 수 있는 것" 1번)
  - 학습은 표본 없이 학습 행 전체 4,292,043행 (사용자 확인 2026-12-07)
  - 요일 원-핫과 표준화는 선형 모델에만 적용 (사용자 확인 2026-12-07)
  - 비교는 Phase 2의 comparison_mask와 report(ref="B1")를 그대로 쓴다 (Phase 2 SDD 결정 C)
  - Phase 2 대조 통과(종료 코드 0)가 실행 전제다 (roadmap 우선순위 원칙 3)
  - 평가 구간은 열지 않는다 (roadmap 우선순위 원칙 1)
  - 실행 환경은 시스템 Python 3.13.2, scikit-learn 1.8.0, joblib 1.5.2, numpy 2.3.1, pandas 2.3.3
```

## 1. 목적

**이 단계가 끝나면, 학습 행 전체로 학습한 회귀 모델 3개(LAD, Ridge, HGB)와 기준선 B0~B3의 검증 구간 지표가 같은 행 집합에서 한 표로 저장되고, 타깃 섞기 누수 검사 결과가 남는다. 이것으로 1차 검증이 완료된다.**

학습된 모델 파일은 Phase 4(평가 구간 1회 실행)에서 그대로 쓴다.

## 2. 범위

### 포함

| 경로 | 내용 |
|---|---|
| `src/ml/models.py` | 선형 설계 행렬, LAD(IRLS), Ridge, HGB 학습·예측, 타깃 섞기 검사, CLI |
| `tests/test_ml_models.py` | §7의 T17–T23 |
| `data/interim/ml_models_v1.joblib` | 학습된 모델 묶음 (git 제외) |
| `results/ml_v1/models_val.csv` | 기준선 4개 + 모델 3개 전체 지표 |
| `results/ml_v1/models_val_by_load_group.csv` | 부하 그룹별 지표 |
| `results/ml_v1/models_val_per_vm.csv` | VM별 MAE |
| `results/ml_v1/lad_coefficients.csv` | LAD 계수(표준화 단위) |
| `results/ml_v1/models_summary.json` | 학습 정보, 누수 검사, B1 대비 결과, 파일 체크섬 |

### 포함하지 않음

| 항목 | 이유 / 언제 |
|---|---|
| 랜덤포레스트, LightGBM | Phase 5 (lightgbm 미설치) |
| 하이퍼파라미터 튜닝, 피처 선택 | Phase 5. 이 단계는 고정값만 쓴다 |
| 분위수 회귀(과소 예측 완화) | Phase 5 |
| B\*, 부트스트랩 신뢰구간, VM 승률 | Phase 3 이후 시간이 남으면 (Phase 2 SDD 미결) |
| 피처 중요도(SHAP 등) | Phase 6 |
| 평가 구간 예측 | Phase 4 SDD |

## 3. 선행 Phase 보정

해당 없음. Phase 1 테이블과 Phase 2 함수를 수정 없이 쓴다.

## 4. 설계 판단

### 결정 A ⭐ 하이퍼파라미터는 팀원 설정을 고정값으로 쓰고, 검증 구간으로 고르지 않는다

| 모델 | 설정 | 출처 |
|---|---|---|
| LAD | IRLS. 가중치 `1 / max(|잔차|, 1e-4)`, 최대 40회, 목적함수 상대 개선 < 1e-5가 2회 연속이면 수렴, 목적함수가 가장 낮았던 계수 사용. 규제 없음 | v1.1 §6 (`src/run_gwa_t12_v11.py` 45행 상수와 같음) |
| Ridge | `sklearn.linear_model.Ridge(alpha=0.1)`, 절편 포함 | v1.1 §6 참고 Ridge (α = 0.1 고정) |
| HGB | `HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=50, early_stopping=True, random_state=42)` | 팀원 코드 `src/run_gwa_t12_v11.py` 449행. 팀원은 `early_stopping`을 지정하지 않아 기본값 `"auto"`(행 수 > 10,000이면 켜짐)였으므로 `True`로 명시. `random_state`는 팀원의 0 대신 프로젝트 `SEED` 42 |

- 검증 구간을 고르는 데 쓰지 않으므로, 이 단계의 검증 지표는 모델 선택으로 부풀려지지 않은 값이다.
- HGB 조기 종료는 **학습 행 안에서** 무작위 10%(`validation_fraction` 기본값)를 떼어 쓴다. 검증 구간 행은 쓰지 않는다.

### 결정 B ⭐ 선형 모델의 설계 행렬

```
입력: FEATURES 38개 중 dow를 뺀 37개 + dow 원-핫 dow_1..dow_6 (dow_0을 기준 범주로 제외) = 43열
표준화: 학습 행의 평균·표준편차(ddof=0). 학습 행 표준편차가 0인 열은 제외하고 이름을 기록
LAD: 표준화 열 + 상수 1 열(절편)
Ridge: 표준화 열, fit_intercept=True (절편은 규제하지 않음)
```

- dow_0을 빼는 이유: 원-핫 7열을 모두 넣으면 절편과 완전 공선이 되어 규제 없는 LAD의 해가 하나로 정해지지 않는다(v1.1 §10-4).
- HGB는 피처 38개를 float32 그대로 쓰고, `dow`는 숫자(0–6)로 둔다.

### 결정 C ⭐ 타깃 섞기 누수 검사 (필수 관문)

```
y_shuf = 학습 행의 y를 VM 안에서 무작위로 섞은 값 (np.random.default_rng(SEED))
LAD_shuf = 결정 A·B와 같은 방식으로 y_shuf에 학습한 LAD
pass_shuffle = MAE(LAD_shuf, 검증 비교 행) >= 0.95 × MAE(B0, 검증 비교 행)
```

- 출처: v1.1 §7 G3③. 섞은 타깃으로 학습한 LAD는 VM별 중앙값, 즉 B0에 가까운 값을 배우는 것이 정상이다. B0보다 **의미 있게** 좋아지면 피처에 미래 정보가 들어갔다는 신호다.
- Phase 2 기준 B0 = 5.8753 → 기준선 5.5815.
- 통과하지 못하면 모델 결과를 판정에 쓰지 않는다(종료 코드 3). 기준값 0.95는 결과를 본 뒤 바꾸지 않는다.

### 결정 D 1차 검증 결과의 표현

각 모델에 대해 `improvement_vs_B1`(= 1 − MAE / MAE_B1)과 `beats_b1`(= improvement > 0)을 요약 파일에 기록한다. 이 값은 **보고용**이며 완료 판정에 넣지 않는다. 모델이 B1을 못 이겨도 1차 검증은 "완료(모델이 단순 규칙을 못 넘음)"로 기록한다.

## 5. 구성 요소

### 5.1 상수 (`src/ml/models.py`)

```python
LAD_MAX_ITER: int = 40
LAD_TOL: float = 1e-5
LAD_DELTA: float = 1e-4
LAD_STALL: int = 2
RIDGE_ALPHA: float = 0.1
HGB_PARAMS: dict = dict(loss="absolute_error", max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                        min_samples_leaf=50, early_stopping=True, random_state=SEED)
SHUFFLE_MARGIN: float = 0.95
MODELS: tuple[str, ...] = ("LAD", "Ridge", "HGB")
DEFAULT_MODELS_OUT: Path = ROOT / "data" / "interim" / "ml_models_v1.joblib"
```

`SEED`, `ROOT`, `FEATURES`는 `ml.dataset`에서 가져온다.

### 5.2 공개 인터페이스

```python
@dataclass(frozen=True)
class LinearDesign:
    columns: list[str]          # 표준화 후 남은 열 이름 (최대 43개)
    mean: np.ndarray            # float64, len(columns)
    std: np.ndarray             # float64, len(columns)
    dropped: list[str]          # 표준편차 0으로 뺀 열

def fit_design(train: pd.DataFrame) -> LinearDesign:
    """학습 행만으로 원-핫 열 구성과 표준화 통계를 정한다 (결정 B)."""

def transform(design: LinearDesign, df: pd.DataFrame) -> np.ndarray:
    """float64 (len(df), len(design.columns)). 절편 열은 넣지 않는다."""

def fit_lad(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """X에 절편 열을 붙여 IRLS로 푼다. 반환: (계수[절편, 열...], {"iters", "converged", "objective"}).
    objective = mean(|y − ŷ|). 가중 정규방정식은 np.linalg.lstsq로 푼다. 행 방향 청크 계산을 허용한다."""

def predict_lad(coef: np.ndarray, X: np.ndarray) -> np.ndarray: ...

def shuffle_within_vm(y: np.ndarray, vm_id: np.ndarray, seed: int = SEED) -> np.ndarray:
    """VM마다 y의 순서를 섞는다. VM별 값의 다중집합은 그대로."""

def train_models(df: pd.DataFrame) -> dict:
    """df: Phase 1 테이블 전체. split == "train" 행만으로 학습한다.
    반환 키: design, lad_coef, lad_info, ridge, hgb, lad_shuf_coef, lad_shuf_info, fit_seconds."""

def predict_models(models: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """{"LAD", "Ridge", "HGB", "LAD_shuf"} → float64 예측, 길이 len(df)."""

def main(argv: list[str] | None = None) -> int:
    """CLI. 성공 0, 입력 오류 1, Phase 2 대조 미통과 2, 타깃 섞기 검사 실패 3."""
```

### 5.3 CLI 절차

```bash
python3 src/ml/models.py [--dataset data/interim/ml_dataset_v1.pkl] [--results-dir results/ml_v1] \
    [--models-out data/interim/ml_models_v1.joblib]
```

1. `dataset_summary.json`의 `content_sha256`과 불러온 테이블의 해시가 다르면 1.
2. `crosscheck.json`이 없거나 `pass`가 true가 아니면 2.
3. `train_models(df)` → `predict_models(models, df)`.
4. 기준선: `ml.baselines.baseline_predictions(df)`. 비교 행: `ml.baselines.comparison_mask(df, 기준선 + LAD·Ridge·HGB 예측)`.
5. `ml.metrics.report(rows, preds, ref="B1")`. `preds` 순서: B0, B1, B2, B3, LAD, Ridge, HGB.
6. 타깃 섞기 검사(결정 C): 같은 비교 행에서 `LAD_shuf`와 B0의 MAE.
7. 모델 묶음(`design`, `lad_coef`, `ridge`, `hgb`)을 `joblib.dump`로 `--models-out`에 저장(`.tmp` 후 교체)하고 SHA-256을 계산.
8. §2 결과 파일을 `.tmp`에 쓴 뒤 교체. 표준 출력에 `overall` 표와 요약을 출력.
9. 종료 코드: 섞기 검사 통과 0, 실패 3. 실패해도 결과 파일은 남긴다.

### 5.4 요약 파일 (`results/ml_v1/models_summary.json`)

| 키 | 내용 |
|---|---|
| `dataset_content_sha256` | 입력 테이블 해시 |
| `n_train_rows`, `n_comparison_rows` | 학습 행 수, 비교 행 수 |
| `design` | `columns`, `dropped` |
| `lad` | `iters`, `converged`, `objective`(학습 MAE) |
| `ridge_alpha` | 0.1 |
| `hgb` | `params`, `n_iter_` |
| `fit_seconds` | 모델별 학습 시간 |
| `shuffle_check` | `lad_shuf_mae`, `b0_mae`, `threshold`(= 0.95 × B0), `pass` |
| `vs_b1` | 모델별 `{"mae", "improvement_vs_B1", "beats_b1"}` |
| `models_file_sha256` | 모델 묶음 파일 체크섬 (Phase 4 대조용) |
| `versions` | python, numpy, pandas, sklearn |

`lad_coefficients.csv`: 컬럼 `term, coef`, 첫 행은 `intercept`, 이후 `design.columns` 순서.

## 6. 기술적 비변경 조건

| # | 조건 | 사유 |
|---|---|---|
| 1 | Phase 1·2 코드(`src/ml/dataset.py`, `baselines.py`, `metrics.py`)와 테스트, 출력 파일을 수정하지 않는다 | 검증·커밋된 슬라이스 |
| 2 | 검증 행(`split == "val"`)의 `y`와 피처를 학습, 표준화, 조기 종료, 설정 선택에 쓰지 않는다 | 누수 방지. 검증 지표를 독립 확인으로 유지 |
| 3 | 결정 A의 하이퍼파라미터와 `SHUFFLE_MARGIN`을 결과를 본 뒤 바꾸지 않는다. 바꾸려면 v2로 올린다 | 사후 조정 방지 |
| 4 | 평가 구간 데이터와 정제 CSV를 읽지 않는다 | 입력은 Phase 1 테이블 하나 |
| 5 | 학습 행을 표본 추출하지 않는다 | 사용자 확정(전체 학습) |
| 6 | 팀원 모듈을 import하지 않는다 | Phase 1 SDD §6 조건 3과 같음 |
| 7 | 새 패키지 의존성을 추가하지 않는다 (scikit-learn, joblib은 설치되어 있음) | 실행 환경 고정 |
| 8 | 모델 파일(`*.joblib`)을 git에 넣지 않는다 | `.gitignore` 규칙, 대용량 |
| 9 | 난수는 `SEED`(42)만 쓴다: 타깃 섞기, HGB `random_state` | 재실행 시 같은 설정 |

## 7. 테스트 전략

### 단위 테스트 (`tests/test_ml_models.py`, 합성 데이터)

| ID | 대상 | 확인 내용 |
|---|---|---|
| T17 | `fit_design`, `transform` | 열은 37 + `dow_1..dow_6` = 43개이고 `dow_0`이 없다. 검증 행 값을 바꿔도 `mean`·`std`가 같다. 학습 행에서 상수인 열은 `dropped`에 들어가고 `columns`에 없다. 변환한 학습 행의 열 평균 ≈ 0, 표준편차 ≈ 1 |
| T18 | `fit_lad` 정확도 | 2,000행 × 5열 합성 데이터(꼬리가 긴 잡음)에서 목적함수가 `QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs")` 해의 목적함수 × 1.001 이하 |
| T19 | `fit_lad` 정보 | `iters <= 40`, 반환 계수 길이 = 열 수 + 1, `objective`가 반환 계수로 다시 계산한 학습 MAE와 같다 |
| T20 | `shuffle_within_vm` | VM별 정렬값이 원래와 같다. 같은 seed로 두 번 부르면 결과가 같다. 원래 순서와 다르다 |
| T21 | HGB 설정 | `train_models`가 만든 `hgb.get_params()`가 `HGB_PARAMS`를 포함한다 |
| T22 | 학습 행만 사용 | 검증 행의 `y`와 피처를 모두 바꿔도 `lad_coef`, `ridge.coef_`, 학습 행에 대한 HGB 예측이 같다 |
| T23 | 배선 | 작은 합성 Phase 1 테이블에서 `predict_models` 출력 키가 `LAD, Ridge, HGB, LAD_shuf`이고 모두 유한하며 길이가 `len(df)` |

### 실제 데이터 실행

| ID | 확인 내용 |
|---|---|
| R1 | CLI 종료 코드 0 (섞기 검사 통과) |
| R2 | `models_val.csv`의 7개 행 `n_rows`가 모두 같고, Phase 2 `crosscheck.json`의 `n_comparison_rows`(1,357,194)와 같다 |
| R3 | `models_val.csv`의 B0~B3 MAE가 `baselines_val.csv`와 같다 (같은 행 집합이므로) |

## 8. 완료 판정

- [ ] `python3 -m pytest -q` 전체 통과 (기존 52개 + T17–T23)
- [ ] `ruff check src/ml tests/test_ml_models.py` 위반 0
- [ ] `python3 src/ml/models.py` 종료 코드 0
- [ ] `python3 -c "import json;print(json.load(open('results/ml_v1/models_summary.json'))['shuffle_check']['pass'])"` 출력 `True`
- [ ] `python3 -c "import pandas as pd;d=pd.read_csv('results/ml_v1/models_val.csv');print(d['n_rows'].nunique(), d['n_rows'].iloc[0])"` 출력 `1 1357194`
- [ ] `python3 -c "import pandas as pd;a=pd.read_csv('results/ml_v1/models_val.csv').set_index('model')['mae'];b=pd.read_csv('results/ml_v1/baselines_val.csv').set_index('model')['mae'];print(bool(((a[b.index]-b).abs()<1e-12).all()))"` 출력 `True`
- [ ] `git diff --stat HEAD~1 -- src/ml/dataset.py src/ml/baselines.py src/ml/metrics.py tests/test_ml_dataset.py tests/test_ml_baselines.py` 출력 없음 (Phase 3를 커밋 1개로 올린 뒤 확인)
- [ ] `git status --short data/interim` 출력 없음

roadmap Phase 3 완료 판정("같은 행 집합의 모델·기준선 MAE 표")은 3·5번째 항목으로 확인한다. 빠진 항목은 없다. 모델이 B1을 이기는지는 완료 판정이 아니다(결정 D).

**섞기 검사 실패 시 (종료 코드 3):** 결과를 판정에 쓰지 않고 Phase 1 피처의 누수 가능성부터 조사한다. 고칠 대상이 Phase 1이면 Phase 1 SDD를 v2로 올린다.

## 9. 미결 사항

| 항목 | 언제 | 비고 |
|---|---|---|
| 랜덤포레스트, LightGBM, 튜닝 | Phase 5 | roadmap "줄일 수 있는 것" 1번 |
| 분위수 회귀 (과소 예측 완화) | Phase 5 | LAD·HGB(절대 오차)는 중앙값을 맞추므로 과소 예측이 50% 근처일 것으로 예상 (팀원 기록 49%) |
| B\*, 부트스트랩, VM 승률 | Phase 3 이후, 시간이 남으면 | Phase 2 SDD 미결에서 이어짐 |
| 피처 중요도 | Phase 6 | 보고서용 |
| 평가 구간 1회 실행 | Phase 4 SDD | 이 단계의 모델 파일과 `models_file_sha256`을 그대로 쓴다. 팀원 개봉 여부, 평가 행 없는 VM 처리도 Phase 4에서 정함 |

## 10. 다음 슬라이스 미리보기

- **Phase 4 SDD (평가 구간 1회)**: Phase 1에 평가 행 생성 경로를 추가하고(Phase 1 SDD v2 또는 별도 모듈), 이 단계의 모델 파일로 기준선과 모델을 동시에 한 번 평가한 뒤 잠금 파일을 만든다.
- 순서 규율: Phase 3 결과(검증 구간)를 보고 모델 설정을 바꾸면 그 사실을 v2에 기록하고, Phase 4 전에 다시 동결한다.
