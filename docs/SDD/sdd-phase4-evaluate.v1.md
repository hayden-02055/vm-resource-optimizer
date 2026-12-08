# SDD — Phase 4: 평가 구간 1회 실행

```yaml
artifact:
  type: sdd
  version: 1
  task: phase4-evaluate
  date: 2026-12-08
  status: confirmed        # 2026-12-08 사용자 확인 (팀원 개봉 여부 unknown)

based_on:
  roadmap: Phase 4
  reference:
    - docs/SDD/sdd-phase1-dataset.v1.md            # 피처·타깃·전처리 규칙
    - docs/SDD/sdd-phase2-baselines.v1.md          # 기준선, 지표
    - docs/SDD/sdd-phase3-models.v1.md             # 모델 파일, models_file_sha256
    - roadmap.md
    - PROGRESS.md
  implementation:
    - src/ml/dataset.py
    - src/ml/baselines.py
    - src/ml/metrics.py
    - src/ml/models.py

decisions_carried_in:
  - 평가 구간은 ts >= CUT2(2013-09-07 01:40 UTC)이며 딱 한 번 연다 (roadmap 우선순위 원칙 1, 팀원 v1.1 §4)
  - 평가에 쓰는 모델은 Phase 3 모델 파일 그대로 (SHA-256 2188fb329d28…). 다시 학습하지 않는다
  - 피처·타깃은 Phase 1의 vm_rows로 만든다. 같은 규칙을 다시 구현하지 않는다
  - 지표는 Phase 2의 report(ref="B1")를 그대로 쓴다
  - 사용자가 Phase 4 착수를 결정 (2026-12-08). 팀원의 평가 구간 개봉 여부는 미확인
```

## 1. 목적

**이 단계가 끝나면, 평가 구간에서 기준선 B0~B3와 모델 LAD·Ridge·HGB를 같은 행 집합으로 딱 한 번 평가한 결과와, 다시 열 수 없게 하는 잠금 파일이 레포에 남는다.**

실행 전에 같은 코드로 검증 구간을 재현하는 예행 연습을 통과해야 한다.

## 2. 범위

### 포함

| 경로 | 내용 |
|---|---|
| `src/ml/evaluate.py` | 평가 행 생성, 모델 불러오기, 예행 연습, 평가 1회 실행, 잠금, CLI |
| `tests/test_ml_evaluate.py` | §7의 T24–T29 |
| `results/ml_v1/rehearsal_summary.json` | 예행 연습 결과 (검증 구간 재현) |
| `results/ml_v1/EVALUATION_OPENED.lock` | 잠금 파일 (git에 커밋) |
| `results/ml_v1/eval.csv`, `eval_by_load_group.csv`, `eval_per_vm.csv` | 평가 구간 지표 |
| `results/ml_v1/eval_summary.json` | 행 수, 일별 VM 수, 정합성 검사, 사전 등록 판정 |

### 포함하지 않음

| 항목 | 이유 / 언제 |
|---|---|
| 모델 재학습, 설정 변경 | 평가 구간 결과를 보고 바꾸면 독립 확인이 아니게 됨 |
| 타깃 섞기 검사 재실행 | Phase 3에서 통과. 모델 파일에 섞은 LAD가 없음 |
| 부트스트랩 신뢰구간, VM 승률 | Phase 6. `eval_per_vm.csv`(VM별 MAE와 행 수)로 평가 구간을 다시 열지 않고 계산 가능 |
| Phase 1~3 코드 수정 | §6 조건 1 |

## 3. 선행 Phase 보정

### C1. 평가 행 생성 경로 (Phase 1 수정 없이 추가)

Phase 1의 `preprocess`는 `ts >= CUT2` 값을 NaN으로 바꾸므로 평가 행을 만들 수 없다(Phase 1 SDD §6 조건 4). Phase 1 코드는 고치지 않고, `evaluate.py`에 **값을 가리지 않는 전처리**를 따로 둔다.

```
1. preprocess(raw)를 그대로 불러 제외 VM 목록과 남은 행(가린 값)을 얻는다
2. raw에서 같은 규칙(중복 시각 첫 행, cores == 0 제외, 같은 제외 VM)으로 행을 고른다 → 값을 가리지 않은 프레임
3. 두 프레임의 (vm_id, ts, cores)가 행 단위로 같은지 확인한다. 다르면 중단
```

### C2. 비교 행 마스크

Phase 2의 `comparison_mask`는 `split == "val"`로 고정되어 있다. 평가에서는 같은 규칙을 `split == "eval"`에 적용하는 `eval_mask`를 이 모듈에 둔다.

### C3. 모델 예측

Phase 3의 `predict_models`는 섞은 LAD 계수(`lad_shuf_coef`)를 요구하지만 모델 파일에는 없다. 이 모듈은 `transform`, `predict_lad`, `ridge.predict`, `hgb.predict`를 직접 불러 LAD·Ridge·HGB만 예측한다.

## 4. 설계 판단

### 결정 A ⭐ 실행 순서와 잠금

```
--rehearse   (몇 번이든 실행 가능, 평가 구간 값을 가린 채 실행)
  1. 입력·데이터셋·모델 파일 체크섬 확인
  2. C1의 전처리(가린 값) → vm_rows → split == "val" 행 선택
  3. 모델 파일로 예측 → report → results/ml_v1/models_val.csv와 비교
  4. 모든 모델의 MAE·RMSE·과소 예측 비율 차이가 1e-9 이하면 통과 → rehearsal_summary.json

--open-eval  (딱 한 번)
  1. 잠금 파일이 있으면 아무것도 읽지 않고 종료 코드 4
  2. rehearsal_summary.json의 pass가 true가 아니면 종료 코드 2
  3. 입력·데이터셋·모델 파일 체크섬 확인 (다르면 1)
  4. 잠금 파일 작성 (이 시점부터 평가 구간이 열린 것으로 본다)
  5. C1 전처리(값을 가리지 않음) → vm_rows
  6. 정합성 검사: 학습·검증 행을 Phase 1 테이블 형식으로 만들어 content_sha256이 Phase 1 값(fbc3b785…)과 같은지
     다르면 평가 지표를 쓰지 않고 종료 코드 5 (잠금은 남음)
  7. ts_t >= CUT2이고 y·피처에 NaN이 없는 행 → split = "eval"
  8. 기준선(B0은 Phase 1 학습 행으로) + 모델 예측 → eval_mask → report(ref="B1")
  9. 결과 파일 작성, 종료 코드 0
```

- 예행 연습은 팀원 기록의 "평가 코드 예행"과 같은 역할이다. 평가 경로의 코드(전처리, 행 선택, 예측, 보고)를 검증 구간에서 미리 검사한다.
- 잠금을 결과 계산보다 **먼저** 만든다. 도중에 실패해도 "열었다"는 사실이 남는다. 실패한 뒤 다시 실행하려면 잠금 파일을 사람이 지워야 하고, 그 사실을 보고서에 적는다.

### 결정 B ⭐ 평가 행이 없는 VM은 따로 제외하지 않는다

Phase 1의 VM 1,154개를 그대로 쓰고, 평가 구간에 유효 행이 있는 VM만 자연스럽게 평가에 들어간다. 팀원은 평가 행이 없는 VM 105개를 학습에서도 뺐지만, 그 기준은 평가 구간을 먼저 봐야 정할 수 있어서 쓰지 않는다. 평가에 들어간 VM 수와 일별 VM 수를 기록한다.

### 결정 C ⭐ 사전 등록 판정 (평가 구간을 열기 전에 고정)

| 질문 | 기준 | 결과 표현 |
|---|---|---|
| 주 질문: 회귀 모델이 단순 규칙보다 나은가 | 평가 MAE: HGB < B1 | `supported` / `not_supported` |
| 보조: 선형 모델도 나은가 | 평가 MAE: LAD < B1 | 같음 |
| 보조: 검증 결과가 유지되는가 | HGB 개선율(평가)과 검증 개선율 +21.4%의 차이 | 수치만 기록 |

- 기준과 비교 대상은 평가 결과를 본 뒤 바꾸지 않는다.
- 과소 예측 비율과 부하 그룹별 결과는 판정에 쓰지 않고 함께 보고한다.

### 결정 D 팀원 개봉 여부

팀원이 평가 구간을 이미 열었는지는 확인되지 않았다. `eval_summary.json`에 `teammate_opened_eval: "unknown"`으로 기록하고, 보고서에 "우리 모델·설정은 평가 구간을 보지 않고 정했다(Phase 1~3 커밋 이력)"는 근거와 함께 적는다.

## 5. 구성 요소

### 5.1 상수와 경로 (`src/ml/evaluate.py`)

```python
LOCK_PATH: Path = DEFAULT_RESULTS / "EVALUATION_OPENED.lock"
REHEARSAL_TOL: float = 1e-9
PHASE1_CONTENT_SHA256: str = "fbc3b78555965cc67b4959a5720e3b7f010e301abc4bd5ea6cc94059fff4c52d"
MODELS_FILE_SHA256: str = "2188fb329d280631020e966d7328291b2c7b27495f5bdfcd85724bc29d01da71"   # models_summary.json
ORDER: tuple[str, ...] = ("B0", "B1", "B2", "B3", "LAD", "Ridge", "HGB")
```

### 5.2 공개 인터페이스

```python
def unmasked_frame(raw: pd.DataFrame, masked: pd.DataFrame) -> pd.DataFrame:
    """C1. raw에서 masked와 같은 행을 값을 가리지 않고 고른다. (vm_id, ts, cores) 불일치 시 ValueError."""

def build_rows(pre: pd.DataFrame) -> pd.DataFrame:
    """VM별 vm_rows를 이어 붙인다. 컬럼: vm_id, slot, ts, ts_end, y, FEATURES (NaN 허용, 필터 없음)."""

def select_split(rows: pd.DataFrame, which: str) -> pd.DataFrame:
    """which ∈ {"train", "val", "eval"}. train·val은 assign_split, eval은 ts >= CUT2.
    y·피처 NaN 행 제외. split 컬럼(category: train, val, eval)을 붙인다."""

def load_models(path: Path, expected_sha256: str) -> dict:
    """체크섬이 다르면 ValueError. 반환: design, lad_coef, ridge, hgb."""

def predict(models: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """C3. {"LAD", "Ridge", "HGB"} → float64."""

def eval_mask(df: pd.DataFrame, preds: dict[str, np.ndarray]) -> np.ndarray:
    """C2. (split == "eval") & 모든 preds가 유한."""

def evaluate_rows(train: pd.DataFrame, target: pd.DataFrame, models: dict, which: str
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """train: Phase 1 학습 행(B0 계산용). target: 평가할 행(split == which).
    기준선 + 모델 예측 → 마스크 → report. 반환: (overall, by_group, per_vm, n_rows)."""

def main(argv: list[str] | None = None) -> int:
    """--rehearse 또는 --open-eval. 종료 코드: 0 성공, 1 입력 오류, 2 예행 미통과, 4 이미 열림,
    5 정합성 검사 실패, 6 예행 불일치."""
```

### 5.3 잠금 파일 내용 (JSON)

| 키 | 내용 |
|---|---|
| `opened_at_utc` | ISO 8601 |
| `git_head` | `git rev-parse HEAD` |
| `models_file_sha256`, `dataset_content_sha256`, `input_sha256` | 체크섬 |
| `sdd` | `docs/SDD/sdd-phase4-evaluate.v1.md` |

### 5.4 `eval_summary.json`

| 키 | 내용 |
|---|---|
| `n_eval_rows`, `n_eval_vms` | 비교 행 수, VM 수 |
| `daily` | UTC 날짜별 `{rows, vms}` |
| `consistency` | 학습·검증 행 재구성 해시, Phase 1 해시, 일치 여부 |
| `preregistered` | 결정 C의 판정과 수치 (HGB·LAD MAE, B1 MAE, 개선율, 검증 개선율) |
| `teammate_opened_eval` | `"unknown"` |
| `lock` | 잠금 파일 내용 |
| `versions`, `elapsed_sec` | 환경, 실행 시간 |

## 6. 기술적 비변경 조건

| # | 조건 | 사유 |
|---|---|---|
| 1 | Phase 1~3 코드·테스트·결과 파일을 수정하지 않는다 | 검증·커밋된 슬라이스. 평가는 동결된 상태로 해야 함 |
| 2 | 모델을 다시 학습하거나 설정을 바꾸지 않는다. 모델 파일 체크섬이 다르면 실행하지 않는다 | 평가는 Phase 3 모델의 독립 확인 |
| 3 | `--open-eval`은 잠금 파일이 있으면 어떤 입력도 읽지 않고 종료한다 | 평가 구간 1회 원칙 |
| 4 | `--rehearse`는 평가 구간 값을 가린 채 실행한다 (`preprocess` 결과만 사용) | 예행 연습에서 평가 값 노출 방지 |
| 5 | 결정 C의 판정 기준을 평가 결과를 본 뒤 바꾸지 않는다 | 사전 등록 |
| 6 | 잠금 파일을 자동으로 지우는 코드를 넣지 않는다 | 재실행은 사람이 결정하고 기록 |
| 7 | 새 패키지 의존성을 추가하지 않는다. 팀원 모듈을 import하지 않는다 | 실행 환경 고정, 재작성 결정 |

## 7. 테스트 전략

### 단위 테스트 (`tests/test_ml_evaluate.py`, 합성 데이터와 임시 디렉터리)

| ID | 대상 | 확인 내용 |
|---|---|---|
| T24 | `unmasked_frame` | 합성 raw에서 `ts >= CUT2` 값이 원래 값 그대로이고, 행 집합이 `preprocess` 결과와 같다. 행이 다르면 `ValueError` |
| T25 | `select_split` | eval은 `ts >= CUT2` 행만, train·val은 `assign_split`과 같은 행. NaN 행 제외 |
| T26 | 학습·검증 행 불변 | 합성 데이터에서 평가 구간 값을 바꿔도 `select_split(build_rows(unmasked), "train"/"val")`이 같다 |
| T27 | `load_models` | 체크섬이 다르면 `ValueError` |
| T28 | 잠금 | 임시 결과 디렉터리에 잠금 파일이 있으면 `main(["--open-eval", ...])`이 4를 반환하고, 입력 파일 경로가 존재하지 않아도 같은 결과(아무것도 읽지 않음) |
| T29 | 예행 미통과 | `rehearsal_summary.json`이 없거나 `pass`가 false면 `--open-eval`이 2를 반환하고 잠금 파일을 만들지 않는다 |

### 실제 데이터

| ID | 확인 내용 |
|---|---|
| R1 | `--rehearse` 종료 코드 0. 7개 비교 대상의 지표가 `models_val.csv`와 1e-9 안에서 같음 |
| R2 | `--open-eval` 종료 코드 0. `consistency.match` true |
| R3 | `--open-eval` 두 번째 실행 종료 코드 4 |

## 8. 완료 판정

실행 순서: 아래 1~3을 통과한 뒤 **사용자 확인을 받고** 4를 실행한다.

- [ ] 1. `python3 -m pytest -q` 전체 통과 (기존 59개 + T24–T29)
- [ ] 2. `ruff check src/ml tests/test_ml_evaluate.py` 위반 0
- [ ] 3. `python3 src/ml/evaluate.py --rehearse` 종료 코드 0
- [ ] 4. `python3 src/ml/evaluate.py --open-eval` 종료 코드 0
- [ ] 5. `python3 src/ml/evaluate.py --open-eval; echo $?` 출력 `4`
- [ ] 6. `python3 -c "import json;print(json.load(open('results/ml_v1/eval_summary.json'))['consistency']['match'])"` 출력 `True`
- [ ] 7. `python3 -c "import pandas as pd;print(pd.read_csv('results/ml_v1/eval.csv')['n_rows'].nunique())"` 출력 `1`
- [ ] 8. `git diff --stat HEAD~1 -- src/ml/dataset.py src/ml/baselines.py src/ml/metrics.py src/ml/models.py tests/test_ml_dataset.py tests/test_ml_baselines.py tests/test_ml_models.py results/ml_v1/models_val.csv` 출력 없음 (Phase 4를 커밋 1개로 올린 뒤 확인)

roadmap Phase 4 완료 판정("최종 결과 파일 + 잠금")은 4·5·7번으로 확인한다.

## 9. 미결 사항

| 항목 | 언제 | 비고 |
|---|---|---|
| 팀원이 평가 구간을 열었는지 | 보고서 작성 전 (Phase 6) | 결정 D. 지금은 `unknown` |
| VM 부트스트랩 신뢰구간, VM 승률 | Phase 6 | `eval_per_vm.csv`로 계산. 평가 구간을 다시 열지 않음 |
| 분위수 회귀, 튜닝, 다른 모델 | Phase 5 | 평가 구간을 이미 연 뒤이므로, 결과를 보고 고른 모델은 "평가 구간 사용 후 선택"으로 보고해야 함 |

## 10. 다음 슬라이스 미리보기

- **Phase 6 (보고서)**: 검증·평가 결과표, 부하 그룹별 결과, 과소 예측, 부트스트랩 신뢰구간, 한계(VM 구성 차이, 공통 측정 공백, 슬롯 시각 어긋남, 팀원 개봉 여부 미확인).
- **Phase 5 (선택)**: 평가 구간을 이미 열었으므로, 여기서 새로 만든 모델의 평가 결과는 독립 확인이 아님을 명시한다.
