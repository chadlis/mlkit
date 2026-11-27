"""The launcher reads feature declarations and the owner's leakage policy before fitting."""

import ast
from pathlib import Path

import yaml

from mlkit import decisions
from mlkit.build import FEATURE_COLUMNS
from mlkit.errors import EXIT_FEATURE, KitError

REGISTRY = "features.yaml"
BUILD_FEATURES = tuple(FEATURE_COLUMNS[1:])


def _refuse(code: str, message: str, **details) -> KitError:
    return KitError(code, EXIT_FEATURE, message, details)


def declared(tree: ast.Module, path: Path) -> tuple[str, ...]:
    values = [
        node.value for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "FEATURES" for target in node.targets)
    ]
    if not values:
        return BUILD_FEATURES
    try:
        names = ast.literal_eval(values[-1])
    except (ValueError, TypeError, SyntaxError):
        names = None
    if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) and name.strip() for name in names):
        raise _refuse("FEATURE_DECLARATION_INVALID", "FEATURES must be a literal sequence of feature names", pipeline=str(path))
    if len(set(names)) != len(names):
        raise _refuse("FEATURE_DECLARATION_INVALID", "FEATURES repeats a feature name", pipeline=str(path))
    if set(names) & {"item_id", "entity_id", "as_of", "label", "partition", "mature"}:
        raise _refuse("FEATURE_DECLARATION_INVALID", "FEATURES cannot include Item metadata or the label", pipeline=str(path))
    return tuple(names)


def require_registered(workdir: Path, names: tuple[str, ...]) -> None:
    path = workdir / REGISTRY
    try:
        registry = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        registry = None
    if not isinstance(registry, dict):
        raise _refuse("FEATURE_REGISTRY_INVALID", "the feature registry must map names to descriptions", registry=str(path))
    missing = sorted(name for name in names if not isinstance(registry.get(name), str) or not registry[name].strip())
    if missing:
        raise _refuse("FEATURE_UNREGISTERED", "the pipeline declares features absent from the registry", features=missing)


def threshold(frame) -> float:
    """Read the owner's ratio to the mean per-date ceiling."""
    field = "leakage.ratio_to_ceiling"
    policy = frame.values.get("leakage")
    if policy is not None and not isinstance(policy, dict):
        raise _refuse("LEAKAGE_THRESHOLD_INVALID", "leakage must be a mapping in the frame", field=field)
    if isinstance(policy, dict) and "threshold" in policy:
        raise _refuse("LEAKAGE_THRESHOLD_INVALID", "replace the absolute leakage.threshold with leakage.ratio_to_ceiling",
                      field=field)
    value = policy.get("ratio_to_ceiling") if isinstance(policy, dict) else None
    if value is None:
        raise _refuse("LEAKAGE_THRESHOLD_MISSING", "the owner must provide leakage.ratio_to_ceiling in the frame", field=field)
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise _refuse("LEAKAGE_THRESHOLD_INVALID", "leakage.ratio_to_ceiling must be a finite number between zero and one", field=field)
    return float(value)


def acknowledgements(workdir: Path, frame_digest: str, build_digest: str) -> set[str]:
    """Read written acknowledgements for this frame and build from the existing decision log."""
    suffix = f" in frame {frame_digest} and build {build_digest}?"
    prefix = "Acknowledge leakage screen for "
    result = set()
    for line in decisions.lines(workdir):
        if not decisions.valid_human_line(line) or line["option"] != "acknowledge":
            continue
        question = line["question"]
        if question.startswith(prefix) and question.endswith(suffix):
            result.add(question[len(prefix):-len(suffix)])
    return result


def refuse_leakage(feature: str, frame_digest: str, build_digest: str) -> None:
    raise _refuse("FEATURE_LEAKAGE_REFUSED", "a feature on its own reaches the leakage threshold without written acknowledgement",
                  feature=feature, frame_digest=frame_digest, build_digest=build_digest)
