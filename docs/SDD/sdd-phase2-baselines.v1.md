# SDD — Phase 2: 기준선과 팀원 수치 대조

```yaml
artifact:
  type: sdd
  version: 1
  task: phase2-baselines
  date: 2026-12-07
  status: confirmed        # 2026-12-07 사용자 확인

based_on:
  roadmap: Phase 2
  reference:
    - docs/SDD/sdd-phase1-dataset.v1.md            # 입력 테이블 스키마
    - roadmap.md
    - data/GWA_T12_ML적합성_검증계획_v1.1.md        # §5 평가지표, §6 기준선 정의
    - results/gwa_t12_v11/validation_precheck.json  # 팀원 검증 MAE (대조 원천)
  implementation:
    - src/ml/dataset.py

decisions_carried_in:
  - 기준선 B0~B3 정의와 MAE 주 지표는 팀원 v1.1 §5·§6을 계승한다 (roadmap 확정)
  - 모든 비교 대상은 같은 검증 행 집합에서 계산한다 (roadmap Phase 3, v1.1 §5)
  - B1 대조가 허용 범위를 벗어나면 Phase 3를 실행하지 않는다 (roadmap 우선순위 원칙 3)
  - 평가 구간은 열지 않는다. Phase 1 테이블에는 평가 행이 없다 (Phase 1 SDD §5.6)
  - 실행 환경은 시스템 Python 3.13.2, pandas 2.3.3, numpy 2.3.1
```

## 1. 목적

**이 단계가 끝나면, 검증 구간의 같은 행 집합에서 기준선 B0~B3의 지표가 계산·저장되고, B1이 팀원 값과 허용 범위 안에서 일치하는지 판정 파일이 남는다.**

Phase 3는 이 단계의 지표 함수와 비교 행 마스크를 그대로 써서 회귀 모델을 같은 조건에서 비교한다.

## 2. 범위

### 포함

| 경로 | 내용 |
|---|---|
| `src/ml/metrics.py` | 지표 함수, 부하 그룹, 비교 보고표 |
| `src/ml/baselines.py` | 기준선 예측, 비교 행 마스크, 팀원 대조, CLI |
| `tests/test_ml_baselines.py` | §7의 T11–T16 |
| `results/ml_v1/baselines_val.csv` | 기준선별 전체 지표 |
| `results/ml_v1/baselines_val_by_load_group.csv` | 부하 그룹별 지표 |
| `results/ml_v1/baselines_val_per_vm.csv` | VM별 MAE |
| `results/ml_v1/crosscheck.json` | 팀원 대조 판정 |

### 포함하지 않음

| 항목 | 이유 / 언제 |
|---|---|
| 회귀 모델 학습·예측 | Phase 3 SDD |
| B\*(VM별 최강 규칙), 부트스트랩 신뢰구간, VM 승률, 급증 구간 MAE | roadmap "줄일 수 있는 것" 2·3번. Phase 3 이후 시간이 남으면 |
| 학습 구간 지표 | 판정에 쓰지 않음. 검증 구간만 계산 |
| Phase 1 코드·출력 수정 | §6 조건 1 |

## 3. 선행 Phase 보정

해당 없음. Phase 1 테이블의 컬럼을 그대로 쓴다.

## 4. 설계 판단

### 결정 A ⭐ B1·B2·B3는 Phase 1 피처 컬럼을 그대로 쓴다

| 기준선 | 정의 (v1.1 §6) | 사용하는 컬럼 |
|---|---|---|
| B0 | VM별 학습 구간 `y` 중앙값 | `split == "train"` 행의 `y`를 VM별 중앙값으로 계산 |
| B1 | 직전 30분 최댓값 `max(x[t−5..t])` | `cpu_max_6` |
| B2 | 어제 같은 시각 `y(t−288)` | `y_lag_288` |
| B3 | 7일 같은 시각 중앙값 | `y_med7` |

같은 정의를 두 번 구현하지 않기 위함이다. Phase 1 테이블은 피처에 NaN이 없으므로 B1~B3는 모든 행에서 정의된다. B0은 학습 행이 없는 VM에서 NaN이다.

- 피처 컬럼은 float32로 저장되어 있다. 예측값은 float64로 바꿔 쓰며, 이로 인한 MAE 차이는 10⁻⁵ 수준이라 판정에 영향이 없다.
- B0의 계산 행은 팀원 설계("학습 구간에서 타깃이 정의되는 모든 행")와 다르다. Phase 1 테이블에는 피처가 모두 정의된 학습 행만 있다. 이 차이도 결정 B의 허용 범위에 포함된다.

### 결정 B ⭐ B1 대조 허용 범위는 상대 차이 10%

```
pass_b1_close  = |MAE_B1(ours) − MAE_B1(teammate)| / MAE_B1(teammate) <= 0.10
pass_b1_lowest = MAE_B1(ours) < min(MAE_B0, MAE_B2, MAE_B3)(ours)
pass           = pass_b1_close and pass_b1_lowest
```

- `MAE_B1(teammate)`은 `results/gwa_t12_v11/validation_precheck.json`의 `val_mae.B1` 값(1.4826…)을 실행 시 읽는다. 상수로 복사하지 않는다.
- 근거: 팀원 기록에서 격자만 바꿔도 검증 B1 MAE가 1.4378(진단, 보정 격자)과 1.4826(v1.1 공식) 사이에서 3.1% 움직였다. 우리 슬롯 규칙, VM 제외, B0 계산 행은 그보다 많이 다르므로 3배 여유를 둔다.
- `pass_b1_lowest`: 팀원 결과에서 B1(1.4826)은 B0~B3 중 가장 낮고, 다음으로 낮은 B3(4.7007)와 3배 이상 차이 난다. 이 순서가 뒤집히면 타깃이나 피처 정렬이 틀렸을 가능성이 크다.
- B0, B2, B3의 팀원 대비 차이는 기록만 하고 판정에 쓰지 않는다.

### 결정 C 비교 행 집합

```
comparison_mask = (split == "val") & 모든 예측값이 유한함
```

Phase 2에서 "모든 예측값"은 B0~B3이다. Phase 3에서는 모델 예측을 더한 같은 규칙을 쓴다. 회귀 모델 예측은 모든 행에서 정의되므로 Phase 3에서도 행 집합은 바뀌지 않는다.

### 결정 D 부하 그룹은 `vm_cpu_mean`(학습 구간 평균 CPU%) 기준

| 라벨 | 구간 |
|---|---|
| `lt1` | [0, 1) |
| `1to5` | [1, 5) |
| `5to20` | [5, 20) |
| `ge20` | [20, ∞) |

v1.1 §5의 경계(<1 / 1–5 / 5–20 / >20)를 반열린 구간으로 확정했다. 값이 경계와 정확히 같으면 위쪽 그룹에 넣는다.

## 5. 구성 요소

### 5.1 `src/ml/metrics.py`

```python
LOAD_BINS: tuple[float, ...] = (0.0, 1.0, 5.0, 20.0, float("inf"))
LOAD_LABELS: tuple[str, ...] = ("lt1", "1to5", "5to20", "ge20")

def mae(y: np.ndarray, pred: np.ndarray) -> float: ...
def rmse(y: np.ndarray, pred: np.ndarray) -> float: ...
def under_rate(y: np.ndarray, pred: np.ndarray) -> float:
    """mean(pred < y). 과소 예측 비율."""

def load_group(vm_cpu_mean: np.ndarray) -> np.ndarray:
    """LOAD_LABELS 중 하나(object 배열). 구간은 [a, b)."""

def report(rows: pd.DataFrame, preds: dict[str, np.ndarray], ref: str = "B1"
           ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """rows: 비교 행만 (컬럼 vm_id, y, vm_cpu_mean). preds 값은 rows와 같은 길이.
    반환:
      overall  [model, n_rows, mae, rmse, under_rate, improvement_vs_ref, vm_median_mae]
      by_group [model, load_group, n_rows, n_vms, mae, under_rate, improvement_vs_ref]
      per_vm   [vm_id, model, n_rows, mae]
    improvement_vs_ref = 1 − mae / mae_ref (같은 그룹 안에서)."""
```

- 입력에 NaN이 있으면 `ValueError`. 비교 행 마스크를 먼저 적용하는 것이 호출자의 책임이다.
- `overall`의 행 순서는 `preds`의 키 순서, `by_group`은 (모델 순서, `LOAD_LABELS` 순서), `per_vm`은 (`vm_id`, 모델 순서).

### 5.2 `src/ml/baselines.py`

```python
TEAMMATE_FILE: Path = ROOT / "results" / "gwa_t12_v11" / "validation_precheck.json"
B1_REL_TOL: float = 0.10
BASELINES: tuple[str, ...] = ("B0", "B1", "B2", "B3")

def baseline_predictions(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """df: Phase 1 테이블 전체(train + val). 반환 배열은 df와 같은 길이, float64.
    B0은 split == "train" 행만으로 VM별 y 중앙값을 계산해 모든 행에 붙인다(학습 행이 없는 VM은 NaN)."""

def comparison_mask(df: pd.DataFrame, preds: dict[str, np.ndarray]) -> np.ndarray:
    """bool 배열. (split == "val") & 모든 preds가 유한."""

def crosscheck(overall: pd.DataFrame, teammate_file: Path = TEAMMATE_FILE) -> dict:
    """결정 B. 반환 키: b1_ours, b1_teammate, b1_rel_diff, pass_b1_close, pass_b1_lowest, pass,
    teammate_val_mae(B0~B3), ours_val_mae(B0~B3)."""

def main(argv: list[str] | None = None) -> int:
    """CLI. 대조 통과 0, 대조 실패 2, 입력 오류 1."""
```

### 5.3 CLI

```bash
python3 src/ml/baselines.py [--dataset data/interim/ml_dataset_v1.pkl] [--results-dir results/ml_v1]
```

1. `--results-dir`의 `dataset_summary.json`에서 `content_sha256`을 읽고, 불러온 테이블에서 다시 계산한 값과 다르면 1을 반환한다.
2. 기준선 예측 → 비교 마스크 → `report` → `crosscheck` 순서로 실행한다.
3. §2의 결과 파일 4개를 `.tmp`에 쓴 뒤 이름을 바꾼다.
4. `crosscheck.json`에 `dataset_content_sha256`과 `n_comparison_rows`를 함께 기록한다.
5. 표준 출력에 `overall` 표와 대조 판정을 출력한다.

## 6. 기술적 비변경 조건

| # | 조건 | 사유 |
|---|---|---|
| 1 | `src/ml/dataset.py`, `tests/test_ml_dataset.py`, Phase 1 출력 파일을 수정하지 않는다 | Phase 1은 검증·커밋된 슬라이스 |
| 2 | 검증 행의 `y`를 어떤 예측값 계산에도 쓰지 않는다. B0은 학습 행만 쓴다 | 누수 방지 |
| 3 | 팀원 수치를 코드에 복사하지 않는다. 실행할 때 `TEAMMATE_FILE`에서 읽는다 | 출처 한 곳 유지 |
| 4 | 팀원 모듈을 import하지 않는다 | Phase 1 SDD §6 조건 3과 같음 |
| 5 | 평가 구간 데이터를 읽지 않는다. 정제 CSV도 읽지 않는다 | 입력은 Phase 1 테이블 하나 |
| 6 | 허용 범위(`B1_REL_TOL`)를 결과를 본 뒤 바꾸지 않는다. 바꾸려면 SDD v2로 올린다 | 사후 기준 조정 방지 |
| 7 | 새 패키지 의존성을 추가하지 않는다 | 실행 환경 고정 |

## 7. 테스트 전략

### 단위 테스트 (`tests/test_ml_baselines.py`, 합성 데이터)

| ID | 대상 | 확인 내용 |
|---|---|---|
| T11 | `mae`, `rmse`, `under_rate` | 손계산 예제 일치. NaN 입력 → `ValueError` |
| T12 | B0 | 검증 행의 `y`를 바꿔도 B0 예측이 같다. 학습 행이 없는 VM은 NaN |
| T13 | B1~B3 | `cpu_max_6`, `y_lag_288`, `y_med7`과 값이 같다 (float64로 변환한 값) |
| T14 | `comparison_mask` | 학습 행과 B0이 NaN인 행은 False. 나머지 검증 행은 True |
| T15 | `load_group` | 0.99 → `lt1`, 1.0 → `1to5`, 5.0 → `5to20`, 20.0 → `ge20`, 1e6 → `ge20` |
| T16 | `report`, `crosscheck` | `improvement_vs_ref`가 ref 모델에서 0. `vm_median_mae`가 VM별 MAE의 중앙값. 팀원 파일 대역(임시 JSON)으로 상대 차이 9%면 통과, 11%면 `pass_b1_close` False. B1이 가장 낮지 않으면 `pass_b1_lowest` False |

### 실제 데이터 실행

| ID | 확인 내용 |
|---|---|
| R1 | CLI 종료 코드 0 (`crosscheck.json`의 `pass`가 true) |
| R2 | 네 개 결과 파일의 `n_rows`가 기준선마다 같다 (같은 행 집합) |

## 8. 완료 판정

- [ ] `python3 -m pytest -q` 전체 통과 (기존 + T11–T16)
- [ ] `ruff check src/ml tests/test_ml_baselines.py` 위반 0
- [ ] `python3 src/ml/baselines.py` 종료 코드 0
- [ ] `python3 -c "import json;print(json.load(open('results/ml_v1/crosscheck.json'))['pass'])"` 출력 `True`
- [ ] `python3 -c "import pandas as pd;print(pd.read_csv('results/ml_v1/baselines_val.csv')['n_rows'].nunique())"` 출력 `1`
- [ ] `git diff --stat HEAD~1 -- src/ml/dataset.py tests/test_ml_dataset.py` 출력 없음 (Phase 1 미변경. Phase 2를 커밋 1개로 올린 뒤 확인)

roadmap Phase 2 완료 판정("검증 구간 B1 MAE가 SDD 허용 범위 안")은 네 번째 항목으로 확인한다. 빠진 항목은 없다.

**대조 실패 시 (종료 코드 2):** Phase 3를 실행하지 않는다. `crosscheck.json`과 부하 그룹별 표를 보고 원인을 찾은 뒤, 고칠 대상이 Phase 1이면 Phase 1 SDD를 v2로 올린다.

## 9. 미결 사항

| 항목 | 언제 | 비고 |
|---|---|---|
| B\*(VM별 최강 규칙)와 부트스트랩 신뢰구간 | Phase 3 이후, 시간이 남으면 | roadmap "줄일 수 있는 것" 2번 |
| VM 승률, 급증 구간(`y > 10`) MAE | Phase 3 이후, 시간이 남으면 | v1.1 §5 보조 지표 |
| 평가 구간 기준선 | Phase 4 SDD | 같은 `report`를 평가 행에 적용 |

## 10. 다음 슬라이스 미리보기

- **Phase 3 SDD (회귀 모델)**: `baseline_predictions`·`comparison_mask`·`report`를 그대로 쓰고 모델 예측을 `preds`에 더한다. 정할 것은 모델 목록(LAD 또는 근사, Ridge, HistGradientBoosting 절대 오차), 학습 표본 크기, `dow` 인코딩, 표준화다.
- 순서 규율: 이 Phase의 대조가 통과(종료 코드 0)해야 Phase 3를 실행한다.
