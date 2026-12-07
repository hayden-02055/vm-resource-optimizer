# SDD — Phase 1: 학습용 데이터셋 생성

```yaml
artifact:
  type: sdd
  version: 1
  task: phase1-dataset
  date: 2026-12-07
  status: confirmed        # 2026-12-07 사용자 확인 (결정 A 포함)

based_on:
  roadmap: Phase 1 (Phase 0 산출물. roadmap은 SDD 하나를 가정했으나 Phase 1·2·3을 슬라이스별 SDD로 나눔)
  reference:
    - roadmap.md
    - PROGRESS.md
    - data/GWA_T12_ML적합성_검증계획_v1.1.md      # 팀원 설계(계승 대상). 코드는 계승하지 않음
    - docs/GWA_T12_정제_CSV_동결기록.md            # 입력 동결 기준
    - results/gwa_t12_v11/split_info.json         # 분할 시각 원천

decisions_carried_in:
  - ML 코드는 새로 작성한다. 팀원 코드(src/run_gwa_t12_v11.py 등)는 참고용으로 두고 import하지 않는다 (roadmap 확정, 2026-12-07)
  - 타깃은 다음 30분 최대 CPU 사용률 y(t) = max(x[t+1..t+6]) (팀원 v1.1 §2 계승)
  - 분할 시각은 상수 CUT1 = 1378129212.4, CUT2 = 1378518005.2 (팀원 실행값 고정, roadmap 확정)
  - 평가 구간(ts >= CUT2)은 Phase 4 전까지 값을 쓰지 않는다 (roadmap 우선순위 원칙 1)
  - 시간 슬롯은 측정 순서대로 한 칸씩, 간격 > 600초는 구간 경계 (사용자 확정 2026-12-07, 공백 표현 방식은 이 SDD의 결정 A)
  - 입력 자원은 CPU + 메모리 + 디스크(읽기·쓰기) + 네트워크(수신·송신) (사용자 확정 2026-12-07)
  - 계절 피처(어제·지난주 같은 시각) 포함 (사용자 확정 2026-12-07)
  - 실행 환경은 시스템 Python 3.13.2, pandas 2.3.3, numpy 2.3.1, pytest 8.3.2, ruff 0.17.5
```

## 1. 목적

**이 단계가 끝나면, 정제본에서 학습·검증 행의 타깃과 피처 38개를 담은 테이블과 요약 파일이 결정론적으로 생성되고, 누수·경계·타깃 테스트가 통과한다.**

Phase 2(기준선)와 Phase 3(회귀 모델)은 이 테이블만 읽는다.

## 2. 범위

### 포함

| 경로 | 내용 |
|---|---|
| `src/ml/__init__.py` | 빈 파일 (패키지 표시) |
| `src/ml/dataset.py` | 전처리, 슬롯 배정, 타깃, 피처, 분할, VM 통계, 출력, CLI(`build`·`--verify`) |
| `tests/test_ml_dataset.py` | §7의 T1–T10 |
| `data/interim/ml_dataset_v1.pkl` | 출력 테이블 (git 제외) |
| `results/ml_v1/dataset_summary.json` | 행 수, 제외 집계, 체크섬, 환경 |
| `results/ml_v1/excluded_vms.csv` | 제외 VM 목록과 사유 |

### 포함하지 않음

| 항목 | 이유 / 언제 |
|---|---|
| 기준선 B0~B3, 지표 함수, 팀원 수치 대조 | Phase 2 SDD |
| 회귀 모델, 표준화, 요일 원-핫 인코딩, 학습 표본 추출 | Phase 3 SDD |
| 평가 구간 행 생성 | Phase 4 SDD |
| 품질 로그(`data/quality/`) 결합 | SUSPECT 판정은 정제본 값을 바꾸지 않음. 1차 검증 범위 밖 |
| Parquet·Feather 출력 | pyarrow 미설치. 새 의존성을 넣지 않음 |
| 기존 파일 수정 | §6 비변경 조건 2 |

## 3. 선행 Phase 보정

해당 없음. 선행 SDD가 없고, 정제 단계 산출물은 읽기만 한다.

## 4. 설계 판단

### 결정 A ⭐ 600초 초과 공백은 빈 슬롯으로 둔다

사용자 확정 규칙("측정 순서대로 한 칸씩, 간격 > 600초면 구간을 끊음")을 그대로 쓰되, **끊긴 자리를 공백 길이만큼의 빈 슬롯(NaN)으로 표현한다.** 공백을 가로지르는 짧은 창(최근값, 30분)은 결측이 생겨 행이 빠지므로 "구간을 끊는다"는 효과가 같다. 1일·7일 창만 공백을 넘어 이어진다.

근거: 정제본 실측 (중복 제거, 할당 0 제외, 활성 행 2,000개 이상 VM 1,177개, 2026-12-07)

| 항목 | 값 |
|---|---|
| 측정 간격 290–310초 | 9,557,583개 |
| 간격 600–900초 / 900–1,800초 / 1,800–3,600초 | 7,308 / 4,706 / 41개. 3,600초 이상 없음 (최대 2,100초 = 7슬롯) |
| 600초 초과 공백으로 나뉜 구간 | 6,030개, VM당 중앙값 6개, 구간 길이 중앙값 1,019슬롯(약 3.5일) |
| VM 100개 이상이 같은 시간대에 겪는 공백 (UTC) | 08-22 21시, 08-25 00시, 08-26 10~11시, 09-05 14시, 09-06 12시, 09-07 04시 |
| **구간 안에서 7일 이력을 가진 행 비율** | **학습 28.0%, 검증 76.1%, 평가 35.1%** (평가는 측정 시각만으로 계산) |

| 대안 | 기각 사유 |
|---|---|
| (a) 구간마다 독립 처리 (확정 규칙의 문자 그대로) | 7일 계절 피처가 구간 안 7일 이력을 요구해 학습 행 72%, 평가 행 65%가 빠진다. 09-07 04시 공통 공백 이후 평가 구간이 거의 비게 된다 |
| (b) 팀원 보정 격자 재구현 | 규칙 4개와 수치 3개(450·150초, 2슬롯)가 필요하고 테스트가 없다. 재작성 취지(단순화)와 맞지 않는다 |
| (c) 절대 격자 `round((ts − ts₀)/300)` | 측정 주기가 300초보다 조금 길어 슬롯 충돌·건너뜀이 생긴다(팀원 v1.0 진단: 빈 슬롯 42,030, 버린 행 24,084) |

알려진 한계: 슬롯 번호는 측정 순서라서 실제 경과 시간과 조금씩 어긋난다(구간 안 누적 차이 중앙값 107초, 90% 722초, 99% 1,320초). "어제 같은 시각"이 실제로 얼마나 어긋나는지는 요약 파일에 기록한다(§5.8 `seasonal_offset_sec`).

### 결정 B ⭐ 측정 간격이 불규칙한 VM은 제외한다

290초 미만 간격이 VM 전체 간격의 1%를 넘으면 제외한다. 현재 해당 VM은 **64번 하나**다. 290초 미만 간격 4,884개가 모두 이 VM에 있고(간격 10% 분위 35초, 최소 1초), 한 측정을 한 슬롯으로 두면 이 VM의 시간축이 무너진다.

### 결정 C 평가 구간 값은 읽은 직후 차단한다

`ts >= CUT2`인 행은 읽은 직후 CPU와 보조 지표 값을 NaN으로 바꾼다. 시각과 코어 수는 남겨서 슬롯 배정과 VM 제외 판정에 쓴다. 검증 행(`ts_end < CUT2`)의 타깃과 피처는 평가 구간 값을 필요로 하지 않으므로 출력은 달라지지 않는다.

### 결정 D 보조 지표는 `log1p`로 압축한 현재값과 30분 평균

메모리 사용량과 디스크·네트워크 처리량은 0이 많고 꼬리가 길다. 지표 5개 × (현재값, 30분 평균) = 10개 피처. 트리 모델에는 단조 변환이라 영향이 없고, 선형 모델에는 이상값의 영향을 줄인다. 정제본에서 6개 값 컬럼의 최솟값은 모두 0이고 결측 셀은 0개라 `log1p`가 정의된다.

### 결정 E 행·VM 처리 규칙은 팀원 v1.1 §1·§4를 계승한다

| 규칙 | 값 | 출처 |
|---|---|---|
| 중복 시각 | `(vm_id, ts)`가 같으면 첫 행만 남김 | v1.1 §1, 정제 v1.2 |
| 할당 0 | `CPU cores == 0` 행 제외 (전부 VM 선두·후미) | v1.1 §1 |
| 활성 행 하한 | 활성 행 2,000개 미만 VM 제외 (실측 73개) | v1.1 §1 |
| 학습 이력 하한 | `ts < CUT1` 활성 행 2,016개 미만 VM 제외 | v1.1 §4 |
| 결측 창 규칙 | §5.5 표 | v1.1 §1.2 |

### 결정 F 출력은 pickle

pyarrow가 없어서 Parquet·Feather를 쓸 수 없다. 자체 생성 파일만 읽으므로 `DataFrame.to_pickle` / `pd.read_pickle`을 쓴다. 출력의 동일성은 바이트가 아니라 내용 해시(§5.8 `content_sha256`)로 판정한다.

## 5. 구성 요소

### 5.1 상수 (`src/ml/dataset.py` 모듈 수준)

```python
CUT1: float = 1378129212.4          # 2013-09-02 13:40 UTC, 학습/검증 경계
CUT2: float = 1378518005.2          # 2013-09-07 01:40 UTC, 검증/평가 경계
STEP_SEC: int = 300
GAP_SEC: int = 600                  # 이 값을 넘는 간격은 공백
H: int = 6                          # 타깃 창 30분
DAY: int = 288
WEEK: int = 2016
MIN_ACTIVE_ROWS: int = 2000
MIN_TRAIN_ROWS: int = 2016
SHORT_INTERVAL_SEC: int = 290
MAX_SHORT_INTERVAL_SHARE: float = 0.01
COVERAGE: float = 0.90              # 36·288 슬롯 창의 최소 관측 비율
INPUT_SHA256: str = "ee2426537153c0dd024e8a828a94acf6984f9940353abdc253574b4a93e65072"
SEED: int = 42                      # --verify의 VM 표본 추출에만 사용
```

### 5.2 입력 컬럼

| 원본 컬럼 | 내부 이름 | dtype |
|---|---|---|
| `vm_id` | `vm_id` | int64 |
| `Timestamp [ms]` (실제 단위는 초) | `ts` | int64 |
| `CPU cores` | `cores` | int64 |
| `CPU usage [%]` | `cpu` | float64 |
| `Memory usage [KB]` | `mem` | float64 |
| `Disk read throughput [KB/s]` | `disk_r` | float64 |
| `Disk write throughput [KB/s]` | `disk_w` | float64 |
| `Network received throughput [KB/s]` | `net_rx` | float64 |
| `Network transmitted throughput [KB/s]` | `net_tx` | float64 |

나머지 3개 컬럼(`CPU capacity provisioned [MHZ]`, `CPU usage [MHZ]`, `Memory capacity provisioned [KB]`)은 읽지 않는다.

### 5.3 전처리 순서 (`preprocess`)

1. 정렬 검사: `vm_id`가 비감소이고 같은 `vm_id` 안에서 `ts`가 비감소인지 확인한다. 아니면 `ValueError`. (실측: 정렬되어 있음)
2. 중복 시각 제거: `(vm_id, ts)` 첫 행 유지.
3. 할당 0 제외: `cores == 0` 행 제거.
4. 평가 구간 차단: `ts >= CUT2` 행의 `cpu, mem, disk_r, disk_w, net_rx, net_tx`를 NaN으로 바꾼다.
5. VM 제외 (사유는 아래 순서로 처음 해당하는 하나만 기록):
   1. `active_rows_lt_2000`: 행 수 < `MIN_ACTIVE_ROWS`
   2. `irregular_interval`: (`ts` 차이 < `SHORT_INTERVAL_SEC`인 간격 수) / (간격 수) > `MAX_SHORT_INTERVAL_SHARE`
   3. `train_rows_lt_2016`: `ts < CUT1`인 행 수 < `MIN_TRAIN_ROWS`

### 5.4 슬롯 배정 (`assign_slots`)

VM 하나의 정렬되고 중복 없는 `ts`에 대해:

```
slot[0] = 0
dt = ts[i] − ts[i−1]
slot[i] = slot[i−1] + 1                     if dt <= GAP_SEC
slot[i] = slot[i−1] + round(dt / STEP_SEC)  if dt >  GAP_SEC   (dt > 600 이므로 증가폭 >= 2)
```

- `round`는 `numpy.rint`(짝수 반올림)를 쓴다. 증가폭이 2 이상이므로 공백마다 빈 슬롯이 1개 이상 생긴다.
- 격자 배열 길이는 `slot[-1] + 1`. 측정이 없는 슬롯의 값은 NaN이고 보간하지 않는다.
- `ts` 격자도 같은 방식으로 만들고 빈 슬롯은 NaN(float64)이다.

### 5.5 타깃과 피처 (VM 하나의 격자 기준)

`x` = CPU 격자, `v` = 보조 지표 격자, `t` = 측정이 있는 슬롯. 창이 격자 범위(0 미만 또는 끝 초과)를 벗어나면 그 부분은 결측으로 본다.

**타깃**

| 이름 | 정의 | 결측 규칙 |
|---|---|---|
| `y` | `max(x[t+1..t+6])` | 6칸 중 하나라도 결측이면 NaN |

**피처 38개** (출력 순서 = 아래 순서)

| 묶음 | 이름 | 정의 | 결측 규칙 |
|---|---|---|---|
| 최근값 (12) | `cpu_lag_0` … `cpu_lag_11` | `x[t−j]`, j = 0…11 | 결측이면 NaN |
| 이동 최대 (3) | `cpu_max_6`, `cpu_max_36`, `cpu_max_288` | `max(x[t−w+1..t])` | w=6: 결측 없어야 함. w=36: 관측 ≥ 33칸. w=288: 관측 ≥ 260칸. 관측값만으로 계산 |
| 이동 평균 (2) | `cpu_mean_36`, `cpu_mean_288` | `mean(x[t−w+1..t])` | 위와 같음 |
| 계절 (4) | `y_lag_288`, `y_lag_576`, `y_lag_2016` | `y[t−288k]`, k = 1, 2, 7 | 해당 `y`가 NaN이면 NaN |
| | `y_med7` | `median(y[t−288k])`, k = 1…7 | 7개 중 하나라도 NaN이면 NaN |
| 보조 지표 (10) | `{m}_log_0` | `log1p(v_m[t])` | 결측이면 NaN |
| | `{m}_log_mean_6` | `log1p(mean(v_m[t−5..t]))` | 결측 없어야 함 |
| 시간 (3) | `hour_sin`, `hour_cos` | `sin(2π·(ts_t mod 86400)/86400)`, `cos(…)` (UTC) | — |
| | `dow` | `pd.to_datetime(ts_t, unit="s").dayofweek` (월=0, UTC), float32로 저장 | — |
| VM 통계 (4) | `vm_cores` | `ts < CUT1` 행의 `cores` 중앙값 | — |
| | `vm_cpu_mean`, `vm_cpu_std`, `vm_cpu_p99` | `ts < CUT1` 행의 `cpu` 평균, 표준편차(`ddof=0`), `np.quantile(·, 0.99)` | — |

- `m` ∈ `mem, disk_r, disk_w, net_rx, net_tx`.
- 33 = ⌈0.9 × 36⌉, 260 = ⌈0.9 × 288⌉.
- `y[t−288]`은 `x[t−287..t−282]`로 계산하므로 슬롯 t 이하 값만 쓴다. `y_lag_576`, `y_lag_2016`, `y_med7`도 마찬가지다.
- VM 통계는 학습 구간 전체를 쓰므로, 학습 행 입장에서는 같은 구간의 뒤쪽 값이 들어간다. 검증 행에는 영향이 없다(팀원 v1.1 §10-7 계승).

### 5.6 분할 (`assign_split`)

`ts_t` = 슬롯 t의 실제 측정 시각, `ts_end` = 슬롯 t+6의 실제 측정 시각(타깃이 정의되면 반드시 존재).

| split | 조건 |
|---|---|
| `"train"` | `ts_end < CUT1` |
| `"val"` | `ts_t >= CUT1` 이고 `ts_end < CUT2` |
| `""` (버림) | 그 밖의 모든 행 (경계에 걸친 행, `ts_t >= CUT2`인 행 포함) |

### 5.7 출력 테이블 (`data/interim/ml_dataset_v1.pkl`)

| 컬럼 | dtype | 비고 |
|---|---|---|
| `vm_id` | int32 | |
| `slot` | int32 | |
| `ts` | int64 | `ts_t` |
| `ts_end` | int64 | 경계 검증용 |
| `split` | category {`train`, `val`} | |
| `y` | float64 | |
| 피처 38개 | float32 | §5.5 순서 |

- 행 조건: `split ∈ {train, val}`이고 `y`와 피처 38개에 NaN이 없음.
- 정렬: `(vm_id, slot)` 오름차순, 인덱스는 0부터 연속.

### 5.8 요약 파일 (`results/ml_v1/dataset_summary.json`)

| 키 | 내용 |
|---|---|
| `input_path`, `input_sha256` | 입력 경로와 실행 시 계산한 SHA-256 |
| `cut1`, `cut2` | 상수값 |
| `n_rows` | `{"raw", "after_dedupe", "after_cores", "after_vm_exclusion"}` |
| `excluded_vms` | 사유별 VM 수 (§5.3 5단계의 세 사유) |
| `n_vms` | `{"used", "train", "val"}` (`train`·`val`은 해당 split 행이 있는 VM 수) |
| `n_empty_slots` | 전체 빈 슬롯 수 |
| `rows` | `{"train", "val"}` |
| `seasonal_offset_sec` | 출력 행에서 `ts_t − ts(t−288) − 86400`과 `ts_t − ts(t−2016) − 604800`의 분위수 {0.5, 0.9, 0.99, 1.0} (기준 슬롯 측정이 있는 행만) |
| `feature_columns` | 피처 38개 이름 (순서 그대로) |
| `content_sha256` | `hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())` |
| `versions` | python, numpy, pandas |
| `elapsed_sec` | 실행 시간 |

`results/ml_v1/excluded_vms.csv`: 컬럼 `vm_id, reason`, `vm_id` 오름차순.

### 5.9 공개 인터페이스 (`src/ml/dataset.py`)

```python
def assign_slots(ts: np.ndarray) -> np.ndarray:
    """ts: int64, 정렬·중복 없음, 길이 >= 1. 반환: int64 슬롯 번호(§5.4)."""

def to_grid(slots: np.ndarray, values: np.ndarray) -> np.ndarray:
    """길이 slots[-1] + 1인 float64 배열. 측정 없는 슬롯은 NaN."""

def target_max(x: np.ndarray, h: int = H) -> np.ndarray:
    """x와 같은 길이. out[t] = max(x[t+1..t+h]), 창에 NaN이 있거나 범위를 벗어나면 NaN."""

def vm_rows(ts: np.ndarray, cores: np.ndarray, values: dict[str, np.ndarray]) -> pd.DataFrame:
    """VM 하나(전처리 완료). values 키: cpu, mem, disk_r, disk_w, net_rx, net_tx.
    반환: 측정이 있는 슬롯마다 한 행. 컬럼 = slot, ts, ts_end, y, 피처 38개(NaN 허용, split 미적용)."""

def assign_split(ts_t: np.ndarray, ts_end: np.ndarray) -> np.ndarray:
    """object 배열: "train" / "val" / "" (§5.6). ts_end가 NaN이면 ""."""

def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """raw: §5.2 내부 이름 컬럼. 반환: (남은 행, excluded_vms[vm_id, reason], 단계별 행 수)."""

def build_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """preprocess → VM별 vm_rows → split·NaN 필터 → §5.7 테이블. dict는 §5.8 중 입력·환경·시간을 뺀 키."""

def main(argv: list[str] | None = None) -> int:
    """CLI. 성공 0, 검증 실패 1."""
```

### 5.10 CLI

```bash
# 생성
python3 src/ml/dataset.py [--input data/vm_all_1250_clean.csv] \
    [--out data/interim/ml_dataset_v1.pkl] [--results-dir results/ml_v1]

# 검증 (§7 V1–V5). 출력 파일과 입력 CSV를 다시 읽는다
python3 src/ml/dataset.py --verify [--n-vms 20]
```

- 입력 SHA-256이 `INPUT_SHA256`과 다르면 생성하지 않고 1을 반환한다.
- 출력은 `.tmp`에 쓴 뒤 이름을 바꾼다(기존 로더와 같은 원자적 교체).

## 6. 기술적 비변경 조건

| # | 조건 | 사유 |
|---|---|---|
| 1 | `data/vm_all_1250_clean.csv`에 쓰지 않는다 | 동결본. 후속 단계의 기준선 체크섬 |
| 2 | 기존 파일(`src/` 바로 아래 `.py`, `tests/test_clean_data.py`, `tests/test_build_clean_csv.py`, `tests/conftest.py`, `data/*.md`, `docs/*.md`, `roadmap.md`, `PROGRESS.md`)을 수정하지 않는다 | 동결기록 유지, 팀원 코드는 참고용으로 보존, 상류 문서 편집 권한은 사람에게 있음 |
| 3 | 팀원 모듈(`src/config.py`, `loaders.py`, `split.py`, `features.py`, `contract.py`, `run_gwa_t12_v11.py` 등)을 import하지 않는다 | 테스트 없는 코드에 의존하지 않기로 한 재작성 결정 |
| 4 | `ts >= CUT2` 행의 값(CPU, 보조 지표)을 어떤 계산에도 쓰지 않는다. 시각과 코어 수만 슬롯 배정과 VM 제외에 쓴다 | 평가 구간 봉인 |
| 5 | `CUT1`, `CUT2`를 데이터에서 다시 계산하지 않는다 | 필터가 달라져도 평가 경계가 움직이지 않게 함 (roadmap 확정) |
| 6 | 빈 슬롯을 보간하지 않는다 | 보간값이 타깃·기준선에 섞이면 B1 정의가 바뀌고 팀원 수치와 대조할 수 없음 |
| 7 | 시점 t의 피처는 슬롯 t 이하의 값만 쓴다. 예외는 VM 통계(`ts < CUT1` 전체)뿐이다 | 누수 방지. 예외는 검증 행에 영향이 없음(결정 E) |
| 8 | 품질 로그를 결합하지 않는다 | SUSPECT는 값을 바꾸지 않음. 1차 검증 범위 밖 |
| 9 | 새 패키지 의존성을 추가하지 않는다 | 실행 환경 고정, 오늘 마감 |
| 10 | 모델·기준선·지표 코드를 넣지 않는다 | Phase 2·3 슬라이스. SDD 1개 = 커밋 1개 |
| 11 | 출력 데이터 파일(`data/interim/*.pkl`)을 git에 넣지 않는다 | 대용량. `.gitignore`의 `data/interim/*` 규칙 |
| 12 | 생성 경로에서 난수를 쓰지 않는다. `--verify`의 VM 표본만 `SEED`를 쓴다 | 재실행 시 `content_sha256` 일치 |

## 7. 테스트 전략

### 단위 테스트 (`tests/test_ml_dataset.py`, 합성 데이터, 실제 CSV를 읽지 않음)

| ID | 대상 | 확인 내용 |
|---|---|---|
| T1 | `assign_slots` | 300초 간격 → 0,1,2,…. 간격 301·600초 → +1. 601초 → +2. 900초 → +3. 2,100초 → +7. 첫 값 0, 강한 단조 증가 |
| T2 | `target_max` | 손계산 예제 일치. 창에 NaN 하나 → NaN. 마지막 6칸 → NaN |
| T3 | 미래 불변 | 길이 3,000칸 이상의 무작위 VM에서 임의의 t 10개에 대해, 슬롯 t+1 이후의 모든 값(CPU·보조)을 바꿔도 `vm_rows` 행 t의 피처 34개(VM 통계 4개 제외, §5.5 예외)가 같다 |
| T4 | `assign_split` | `ts_end = CUT1 − 1` → train, `= CUT1` → "". `ts_t = CUT1`, `ts_end = CUT2 − 1` → val. `ts_t < CUT1 <= ts_end` → "". `ts_t >= CUT2` → "" |
| T5 | 평가 구간 차단 | 합성 raw에서 `ts >= CUT2` 행의 값만 바꿔 `build_dataset`을 두 번 돌리면 `content_sha256`이 같다 |
| T6 | `preprocess` | 중복 시각 → 첫 행 유지. `cores == 0` 행 제거. 1,999행 VM → `active_rows_lt_2000`. 짧은 간격 2% VM → `irregular_interval`. 학습 행 2,015개 VM → `train_rows_lt_2016`. 정렬 위반 → `ValueError` |
| T7 | 관측 비율 규칙 | 288칸 창에 결측 28칸 → `cpu_mean_288`이 관측값 평균과 같음. 결측 29칸 → NaN. 36칸 창은 결측 3칸 허용, 4칸 → NaN |
| T8 | 계절 피처 | `y_lag_288[t] == y[t−288]`. 7개 중 하나가 NaN → `y_med7` NaN. 값 7개 손계산 중앙값 일치 |
| T9 | VM 통계 | `ts >= CUT1` 행의 CPU를 바꿔도 `vm_cpu_mean/std/p99`, `vm_cores`가 같다 |
| T10 | 공백 | 700초 공백이 있으면 빈 슬롯 1칸이 생기고, 공백 직후 11칸 이내 행은 `cpu_lag_*` 결측으로 출력에서 빠진다 |

### 실제 데이터 검증 (`--verify`)

| ID | 확인 내용 |
|---|---|
| V1 | 요약 파일의 `input_sha256 == INPUT_SHA256`, `cut1 == CUT1`, `cut2 == CUT2` |
| V2 | 출력의 `y`와 피처 38개에 NaN 없음. `split`의 값은 `train`, `val`뿐 |
| V3 | train 행 `ts_end.max() < CUT1`. val 행 `ts.min() >= CUT1`이고 `ts_end.max() < CUT2`. `ts >= CUT2` 행 없음 |
| V4 | 출력에서 다시 계산한 `content_sha256`이 요약 파일 값과 같음 |
| V5 | `SEED`로 고른 VM 20개에서 행 50개씩: 원본 CSV에서 그 VM의 `ts_t` 이후 값을 바꿔 `vm_rows`를 다시 만들면 그 행의 피처 34개(VM 통계 제외)가 출력과 같음 |

범위 제한: 행 수가 팀원 값(학습 3,833,946 / 검증 1,282,806)과 같은지는 확인하지 않는다. 슬롯·제외 규칙이 달라 같을 이유가 없다. 대조는 Phase 2에서 B1 MAE로 한다.

## 8. 완료 판정

- [ ] `python3 -m pytest -q` 전체 통과 (기존 32개 + T1–T10)
- [ ] `ruff check src/ml tests/test_ml_dataset.py` 위반 0
- [ ] `python3 src/ml/dataset.py` 종료 코드 0, §5.7·§5.8 파일 3개 생성
- [ ] `python3 src/ml/dataset.py --verify` 종료 코드 0 (V1–V5)
- [ ] 생성을 두 번 실행한 뒤 `python3 -c "import json;print(json.load(open('results/ml_v1/dataset_summary.json'))['content_sha256'])"` 출력이 같음
- [ ] `shasum -a 256 data/vm_all_1250_clean.csv` 결과가 `ee2426537153c0dd024e8a828a94acf6984f9940353abdc253574b4a93e65072`
- [ ] `git diff --stat main -- src/ tests/ ':!src/ml' ':!tests/test_ml_dataset.py'` 출력 없음 (기존 파일 미변경)
- [ ] `git status --short data/interim` 출력 없음 (출력 데이터가 git 추적 대상 아님)

roadmap Phase 1 완료 판정 대비: "구간별 행 수와 VM 수 기록"은 요약 파일 `rows`, `n_vms` 키로 충족한다. 빠진 항목은 없다.

## 9. 미결 사항

| 항목 | 언제 | 비고 |
|---|---|---|
| B1 대조 허용 범위 | Phase 2 SDD | 슬롯 규칙이 달라 행 집합이 다름. 팀원 B1 검증 MAE 1.4826 |
| 학습 데이터 크기(전체/표본) | Phase 3 SDD | 이 단계의 `rows.train` 값을 보고 결정 |
| `dow` 인코딩, 표준화 | Phase 3 SDD | 이 단계는 `dow`를 0–6 숫자로만 저장 |
| 평가 구간 행 생성 | Phase 4 SDD | §6 조건 4를 Phase 4에서만 푼다 |
| 슬롯 번호와 실제 시각의 어긋남 보정 | Phase 3 이후 | `seasonal_offset_sec`가 클 때만 재검토 |
| Hampel 임계값 | Phase 3 이후 | 정제본 값에 영향 없음 (PROGRESS 미결 표) |
| 다른 자원을 예측 대상으로 확장 | Phase 5 | roadmap Phase 5 |

## 10. 다음 슬라이스 미리보기

- **Phase 2 SDD (기준선 + 대조)**: `ml_dataset_v1.pkl`의 `cpu_max_6`(= B1), `y_lag_288`(= B2), `y_med7`(= B3)과 학습 행 `y`의 VM별 중앙값(= B0)으로 기준선을 계산한다. 지표 함수(MAE, RMSE, 과소 예측 비율, 부하 그룹별 MAE)와 B1 대조 허용 범위를 정한다. 이 Phase 1 구현과 병행해서 쓸 수 있다.
- **Phase 3 SDD (회귀 모델)**: 선형(LAD 또는 근사, Ridge 참고)과 HistGradientBoosting(절대 오차). Phase 2의 대조가 통과해야 실행한다.
- 순서 규율: Phase 2 대조가 허용 범위를 벗어나면 Phase 3 실행을 멈추고 원인부터 찾는다(roadmap 우선순위 원칙 3).
