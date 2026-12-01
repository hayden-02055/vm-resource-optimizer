"""인수 검사: 데이터 담당에게 받은 파일이 우리가 기대하는 형태인지 확인한다.
FAIL이 하나라도 있으면 적합성 검증을 시작하기 전에 데이터 담당과 맞춰야 한다."""
import numpy as np
import pandas as pd

from .config import DAY, H, REQUIRED_COLS, SOURCES, SPLIT, STEP_SEC, STEP_TOL_SEC

# 피처(그제 같은 창)·분할·타깃을 모두 만들려면 VM당 최소 이 정도 행이 필요
MIN_ROWS_PER_VM = int((2 * DAY + H) / SPLIT[0]) + 1


def validate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(check, ok, detail, level="FAIL"):
        rows.append({"검사": check, "결과": "PASS" if ok else level, "내용": detail})

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    add("필수 컬럼", not missing, f"누락: {missing}" if missing else f"{REQUIRED_COLS} 모두 있음")
    if missing:
        return pd.DataFrame(rows)

    add("timestamp 형식", np.issubdtype(df["timestamp"].dtype, np.datetime64), str(df["timestamp"].dtype))
    bad_src = set(df["source"].unique()) - SOURCES
    add("source 값", not bad_src, f"허용 밖 값: {bad_src}" if bad_src else f"{sorted(df['source'].unique())}")

    dup = df.duplicated(["vm_id", "timestamp"]).sum()
    add("중복 (vm_id, timestamp)", dup == 0, f"{dup}행")

    sorted_ok = df.groupby("vm_id", sort=False)["timestamp"].apply(lambda s: s.is_monotonic_increasing).all()
    add("VM별 시간 정렬", sorted_ok, "정렬됨" if sorted_ok else "정렬 안 됨 → load_handoff()가 정렬해 줌", "WARN")

    d = df.groupby("vm_id", sort=False)["timestamp"].diff().dt.total_seconds().dropna()
    off = (d - STEP_SEC).abs() > STEP_TOL_SEC
    add("5분 간격 규칙성", off.mean() < 0.001,
        f"간격이 {STEP_SEC}±{STEP_TOL_SEC}초를 벗어난 비율 {off.mean():.3%} (최대 간격 {d.max() / 60:.0f}분). "
        "shift 기반 피처는 '1행 = 5분'을 가정하므로 공백은 빈 행으로 채워져 있어야 함")

    na = df["cpu_pct"].isna().mean()
    add("cpu_pct 결측", na == 0, f"{na:.3%}", "WARN" if na < 0.01 else "FAIL")

    lo, hi = df["cpu_pct"].min(), df["cpu_pct"].max()
    add("cpu_pct 범위 0~100", lo >= 0 and hi <= 100, f"min {lo:.2f}, max {hi:.2f}", "WARN")

    n = df.groupby("vm_id").size()
    short = (n < MIN_ROWS_PER_VM).sum()
    add("VM당 행 수", short == 0,
        f"VM {len(n)}개, 행 수 중앙값 {int(n.median())}, 최소 {n.min()} — {MIN_ROWS_PER_VM}행 미만 VM {short}개", "WARN")

    std = df.groupby("vm_id")["cpu_pct"].std()
    const = (std.fillna(0) < 0.01).sum()
    add("상수 VM", const == 0, f"cpu_pct가 사실상 변하지 않는 VM {const}개 (예측할 신호 없음 — 별도 집계 권장)", "WARN")

    # 같은 시계열이 다른 vm_id로 두 번 들어있는지(누수 점검 ④ 중복 VM 파일)
    h = df.groupby("vm_id", sort=False)["cpu_pct"].apply(lambda s: pd.util.hash_pandas_object(s.round(4), index=False).sum())
    dup_vm = h.duplicated(keep=False)
    add("중복 VM 시계열", not dup_vm.any(), f"동일 시계열 VM {int(dup_vm.sum())}개: {list(h[dup_vm].index[:6])}")

    if "outlier_flag" in df.columns:
        add("이상치 표시 비율", True, f"{df['outlier_flag'].mean():.3%} — 급증(타깃 신호)이 이상치로 지워지지 않았는지 EDA로 확인")
    else:
        add("이상치 표시 컬럼", False, "outlier_flag 없음 → 어떤 행이 바뀌었는지 추적 불가. 데이터 담당에게 요청 권장", "WARN")
    if "imputed" not in df.columns:
        add("보간 표시 컬럼", False, "imputed 없음 → 보간 행을 평가에서 뺄 수 없음. 데이터 담당에게 요청 권장", "WARN")

    return pd.DataFrame(rows)
