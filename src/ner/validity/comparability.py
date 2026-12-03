"""비교 가능성 축 — 두 실험이 '같은 자'로 측정됐는지 판정.

RULER_FIELDS가 자다. data_fingerprint는 test gold와 선택한 그룹 값의 지문이라
파일 경로가 아니라 분할 입력의 정체성을 비교하고, seed·stratify는 fold 멤버십을
결정하므로 paired 비교의 전제가 된다. 그래서 variance는 comparability에 의존한다.
"""
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

from ner.validity._common import _fold_dirs, _load_json

# 비교 가능성(같은 자) 판정에 쓰는 필드 — 이 값이 하나라도 다르면 두 실험은
# 서로 다른 자로 잰 것이라 비교를 거부한다.
#
# data_fingerprint는 test gold와 선택한 그룹 값의 정체성이라 data_path를
# 대체한다. 경로가 같아도 내용이나 그룹이 바뀌면 다른 자이고, 경로만 바뀌어도
# 입력이 같으면 같은 자다. seed·stratify는 fold 멤버십을 결정하므로 paired
# 비교(fold별 Δ 짝짓기)가 성립하려면 자에 포함돼야 한다.
RULER_FIELDS = ("lang", "data_fingerprint", "kfold", "group_key",
                "seed", "stratify")


def _is_integer(value: object) -> bool:
    """bool을 제외한 JSON 정수인지 판정한다."""
    return isinstance(value, int) and not isinstance(value, bool)


def _load_json_object(path: Path, display_path: str) -> Tuple[Optional[dict],
                                                              Optional[str]]:
    """JSON object를 읽고 파싱 실패를 판정 사유로 변환한다."""
    try:
        value = _load_json(path)
    except UnicodeDecodeError as exc:
        return None, (
            f"{display_path}: invalid UTF-8 at byte {exc.start}"
        )
    except json.JSONDecodeError as exc:
        return None, (
            f"{display_path}: invalid JSON at line {exc.lineno}, "
            f"column {exc.colno}"
        )
    except OSError as exc:
        return None, (
            f"{display_path}: cannot read ({type(exc).__name__})"
        )
    if not isinstance(value, dict):
        return None, (
            f"{display_path}: expected JSON object, got "
            f"{type(value).__name__}"
        )
    return value, None


def run_config(run_dir: Path) -> dict:
    """실험의 split 구성을 첫 fold metrics.json 에서 읽는다.

    RULER_FIELDS(lang·data_fingerprint·kfold·group_key·seed·stratify)는 첫
    fold에서 읽고, gate가 나머지 fold와의 일치를 별도로 확인한다. fold_index
    (fold 축)·train_seed(학습 재현 축)만 fold마다 달라 자에서 제외한다.
    """
    folds = _fold_dirs(Path(run_dir))
    if not folds:
        raise FileNotFoundError(
            f"no fold*/metrics.json found under {run_dir}")
    return _load_json(folds[0] / "metrics.json")


def _run_structure_issues(run_dir: Path) -> List[str]:
    """run의 실제 fold index가 선언한 K-fold를 완전히 이루는지 검사한다."""
    run_dir = Path(run_dir)
    artifact_issues = []
    folds = []
    for artifact in sorted(run_dir.glob("fold*"), key=lambda path: path.name):
        if re.fullmatch(r"fold(?:0|[1-9][0-9]*)", artifact.name) is None:
            artifact_issues.append(
                f"noncanonical fold artifact {artifact.name!r}"
            )
        elif not artifact.is_dir():
            artifact_issues.append(
                f"fold artifact {artifact.name!r} is not a directory"
            )
        else:
            folds.append(artifact)
    if artifact_issues:
        return artifact_issues
    if not folds:
        return ["no fold*/metrics.json found"]
    folds.sort(key=lambda fold: int(fold.name[len("fold"):]))
    issues = [
        f"{fold.name}/metrics.json: missing or not a regular file"
        for fold in folds
        if not (fold / "metrics.json").is_file()
    ]
    readable_folds = [
        fold for fold in folds if (fold / "metrics.json").is_file()
    ]
    if not readable_folds:
        return issues
    config, error = _load_json_object(
        readable_folds[0] / "metrics.json",
        f"{readable_folds[0].name}/metrics.json",
    )
    if error:
        return [*issues, error]
    kfold = config.get("kfold")
    if not _is_integer(kfold) or kfold < 1:
        return [f"kfold: invalid declared value {kfold!r}"]
    actual = [int(fold.name[len("fold"):]) for fold in folds]
    expected = list(range(kfold))
    if actual != expected:
        issues.append(f"fold indexes {actual} != expected {expected}")
    pooled_path = run_dir / "pooled_metrics.json"
    if not pooled_path.is_file():
        issues.append("pooled_metrics.json: missing or not a regular file")
        return issues
    pooled, error = _load_json_object(pooled_path, "pooled_metrics.json")
    if error:
        issues.append(error)
        return issues
    pooled_n_folds = pooled.get("n_folds")
    if not _is_integer(pooled_n_folds):
        issues.append(
            f"pooled n_folds {pooled_n_folds!r} must be an integer"
        )
    elif pooled_n_folds != kfold:
        issues.append(
            f"pooled n_folds {pooled_n_folds!r} != declared kfold {kfold}"
        )
    for fold_index, fold in zip(actual, folds):
        if not (fold / "metrics.json").is_file():
            continue
        metrics, error = _load_json_object(
            fold / "metrics.json", f"{fold.name}/metrics.json"
        )
        if error:
            issues.append(error)
            continue
        recorded = metrics.get("fold_index")
        if not _is_integer(recorded):
            issues.append(
                f"{fold.name}: fold_index {recorded!r} must be an integer"
            )
        elif recorded != fold_index:
            issues.append(
                f"{fold.name}: fold_index {recorded!r} != directory index "
                f"{fold_index}"
            )
        fold_kfold = metrics.get("kfold")
        if not _is_integer(fold_kfold):
            issues.append(
                f"{fold.name}: kfold {fold_kfold!r} must be an integer"
            )
        _, ruler_issues = check_comparable(config, metrics)
        issues.extend(f"{fold.name}: {issue}" for issue in ruler_issues)
    return issues


def check_comparable(cfg_a: dict, cfg_b: dict) -> Tuple[bool, List[str]]:
    """두 실험이 같은 자(split 구성)로 측정됐는지 판정한다.

    RULER_FIELDS 중 하나라도 다르면 비교 불가로 보고 사유를 반환한다.
    키 자체가 없으면(스키마 드리프트) 같은 자임을 확인할 수 없으므로
    조용히 통과시키지 않고 비교 불가 사유로 올린다(fail-loud). group_key
    값이 null 인 것과 키가 아예 없는 것은 구분한다 — null 은 유효한 값이다.
    """
    issues = []
    for field in RULER_FIELDS:
        if field not in cfg_a or field not in cfg_b:
            issues.append(f"{field}: missing (cannot verify same ruler)")
        elif cfg_a[field] != cfg_b[field]:
            issues.append(f"{field}: {cfg_a[field]!r} != {cfg_b[field]!r}")
    return (not issues, issues)
