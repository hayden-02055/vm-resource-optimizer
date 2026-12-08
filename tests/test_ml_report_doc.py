"""Phase 6b 보고서 정합성 테스트 T40–T43 (docs/SDD/sdd-phase6-report-doc.v1.md §7).
실제 보고서와 실제 결과 파일을 읽는다. 6a를 다시 실행하지 않는다."""
import json
import re
from pathlib import Path

from ml.dataset import ROOT
from ml.report import FIGURES

REPORT: Path = ROOT / "docs" / "GWA_T12_ML_보고서.md"
TABLES: Path = ROOT / "results" / "ml_v1" / "report" / "tables.md"
SOURCES: tuple[Path, ...] = tuple(ROOT / "results" / "ml_v1" / name for name in (
    "report/report_summary.json", "dataset_summary.json", "crosscheck.json",
    "models_summary.json", "eval_summary.json", "rehearsal_summary.json",
))
HEADINGS: tuple[str, ...] = (
    "# VM CPU 사용률 예측: 다음 30분 최대 CPU 사용률 회귀 (GWA-T-12 fastStorage)",
    "## 1. 요약",
    "## 2. 문제 정의와 데이터",
    "## 3. 데이터셋 구성",
    "## 4. 학습 구간 탐색",
    "## 5. 방법",
    "## 6. 결과",
    "## 7. 해석: 모델은 무엇을 쓰는가",
    "## 8. 한계",
    "## 9. 결론",
    "## 부록 A. 재현 방법",
    "## 부록 B. 문서·결과 파일",
)
DECIMAL = re.compile(r"[+\-−]?\d+\.\d+%?")
COMMA_INT = re.compile(r"\d{1,3}(?:,\d{3})+")
FENCE = re.compile(r"```.*?```", re.DOTALL)
TOL = 1e-9


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _tables(text: str) -> list[str]:
    """연속한 `|`로 시작하는 줄 묶음 = 표 하나. 코드 블록 밖만."""
    out, cur = [], []
    for line in FENCE.sub("", text).splitlines():
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            out.append("\n".join(cur))
            cur = []
    if cur:
        out.append("\n".join(cur))
    return out


def _numbers(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int | float):
        return [float(obj)]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _numbers(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _numbers(v)]
    return []


def _source_values() -> tuple[list[float], set[int]]:
    """F = SOURCES의 모든 수 ∪ tables.md의 토큰 (백분율은 /100)."""
    floats: list[float] = []
    for path in SOURCES:
        floats += _numbers(json.loads(_text(path)))
    tables = _text(TABLES)
    for tok in DECIMAL.findall(tables):
        t = tok.replace("−", "-")
        floats.append(float(t.rstrip("%")) / (100 if t.endswith("%") else 1))
    ints = {int(f) for f in floats if float(f).is_integer()}
    ints |= {int(tok.replace(",", "")) for tok in COMMA_INT.findall(tables)}
    return floats, ints


def _checked_body(text: str) -> str:
    """코드 블록·코드 스팬·링크 대상(경로)을 지운 본문."""
    text = FENCE.sub("", text)
    text = re.sub(r"`[^`\n]*`", "", text)
    return re.sub(r"\]\([^)]*\)", "]", text)


def _token_ok(tok: str, floats: list[float], ints: set[int]) -> bool:
    t = tok.replace("−", "-")
    if "." not in t:
        return int(t.replace(",", "")) in ints
    pct = t.endswith("%")
    body = t.rstrip("%").lstrip("+-")
    digits = len(body.split(".")[1])
    value = float(body)
    return any(abs(round(abs(100 * f if pct else f), digits) - value) < TOL for f in floats)


def test_t40_headings_in_order():
    lines = FENCE.sub("", _text(REPORT)).splitlines()
    found = [ln for ln in lines if ln.startswith(("# ", "## "))]
    assert found == list(HEADINGS)


def test_t41_image_links_resolve_and_use_all_figures():
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", _text(REPORT))
    assert links, "이미지 링크가 없다"
    for link in links:
        assert (REPORT.parent / link).resolve().is_file(), link
    assert {Path(link).name for link in links} == set(FIGURES)


def test_t42_tables_copied_verbatim():
    source = {t.splitlines()[0]: t for t in _tables(_text(TABLES))}
    copied = [t for t in _tables(_text(REPORT)) if t.splitlines()[0] in source]
    for table in copied:
        assert table == source[table.splitlines()[0]], table.splitlines()[0]
    assert len(copied) >= 4


def test_t43_numbers_come_from_result_files():
    floats, ints = _source_values()
    body = _checked_body(_text(REPORT))
    tokens = DECIMAL.findall(body) + COMMA_INT.findall(body)
    bad = sorted({tok for tok in tokens if not _token_ok(tok, floats, ints)})
    assert not bad, f"출처 파일에 없는 수치: {bad}"
