"""The launcher, the only way to fit and score: `mlkit run --reference | --pipeline PATH`, each with `--null` for a permuted target.

Every run appends its line, refused ones included, to `experiments/registry.jsonl`. A scored run writes `preds/<run_id>.csv.gz`
of the mature dev Items. The held-out References are refused before any file of the build is read, and the exploration
budget is checked before any fit."""

import ast
import csv
import importlib.util
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import random
import subprocess
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from mlkit import frame as frames
from mlkit import evaluator_context, features, gate, stops
from mlkit.build import TRAINING_FILE, read_build_artifact
from mlkit.errors import EXIT_BUDGET, EXIT_DATA, EXIT_FEATURE, EXIT_HELD_OUT, EXIT_INVALID, EXIT_OPEN_STOP, EXIT_STOP, KitError

PREDS_COLUMNS = ["entity_id", "as_of", "window", "mature", "label", "score"]
REGISTRY = Path("experiments") / "registry.jsonl"
HELD_OUT = "references-held_out.csv"
NULL_RULE, NULL_Z, NULL_SEED = "null-hypergeometric-z@1", 3, 0
CANDIDATES_RULE = "candidates-unchanged@1"
TOO_GOOD_RULE, STAGNATION_RULE, BUDGET_RULE = "too-good@1", "stagnation@1", "budget-reached@1"


def recall_at_top(rows, fraction: float) -> tuple[float | None, dict[str, float | None]]:
    """Recall among the top `fraction` of scores per date (ceil of the count; ties by item_id ascending), averaged over the dates that hold a positive.

    `rows` holds (as_of, item_id, score, label)."""
    by_date = defaultdict(list)
    for as_of, item_id, score, label in rows:
        by_date[as_of].append((-float(score), item_id, int(label)))
    per_date = {}
    for as_of, ranked in sorted(by_date.items()):
        ranked.sort()
        positives = sum(label for _, _, label in ranked)
        top = math.ceil(Fraction(str(fraction)) * len(ranked))
        per_date[as_of] = sum(label for _, _, label in ranked[:top]) / positives if positives else None
    values = [value for value in per_date.values() if value is not None]
    return (sum(values) / len(values) if values else None), per_date


def _csv_input(path: Path, snapshots: dict[str, bytes] | None):
    if snapshots is not None:
        return io.StringIO(snapshots[path.name].decode("utf-8"), newline="")
    return path.open(encoding="utf-8", newline="")


def _table(path: Path, snapshots: dict[str, bytes] | None) -> list[dict]:
    with _csv_input(path, snapshots) as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registry_lines(workdir: Path) -> list[dict]:
    path = workdir / REGISTRY
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(workdir: Path, line: dict) -> None:
    path = workdir / REGISTRY
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, sort_keys=True) + "\n")


def kit_commit() -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def _build_digest(entry) -> str | None:
    """A versioned file entry or the digest recorded by an earlier build."""
    return entry.get("sha256") if isinstance(entry, dict) else entry


def _checked_build(build_dir: Path, frame: frames.Frame, *, snapshot_files: bool = False) -> tuple[dict, dict[str, bytes]]:
    if (build_dir / HELD_OUT).exists():
        raise KitError("HELD_OUT_REFUSED", EXIT_HELD_OUT, f"{build_dir} holds {HELD_OUT}: the launcher refuses a build made for the evaluator job",
                       {"build": str(build_dir)})
    try:
        manifest = build_dir / "build.json"
        if snapshot_files:
            data = read_build_artifact(manifest)
            if data is None:
                raise FileNotFoundError(manifest)
            report = json.loads(data.decode("utf-8"))
        else:
            report = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise KitError("BUILD_MISSING", EXIT_DATA, f"no build.json in {build_dir}: run mlkit build first", {"build": str(build_dir)}) from None
    files, kit_files = report["files"], report["kit_files"]
    if HELD_OUT in files or HELD_OUT in kit_files:
        raise KitError("HELD_OUT_REFUSED", EXIT_HELD_OUT, f"{build_dir}/build.json names {HELD_OUT}: the launcher refuses a build made for the evaluator job",
                       {"build": str(build_dir)})
    if report["frame_digest"] != frame.digest:
        raise KitError("FRAME_CHANGED", EXIT_INVALID, "the frame is not the one the build was made with: build again",
                       {"build_frame_digest": report["frame_digest"], "frame_digest": frame.digest})
    if TRAINING_FILE in files or (TRAINING_FILE in kit_files and not frame.training_only):
        raise KitError("TRAINING_BUILD_INVALID", EXIT_DATA, "training.csv belongs only in kit_files under a declared training policy")
    if frame.training_only and TRAINING_FILE not in kit_files:
        raise KitError("TRAINING_BUILD_MISSING", EXIT_DATA, "the framed training-only data is missing from the build report")
    expected_kit_files = {"features.csv", TRAINING_FILE} if frame.training_only else {"features.csv"}
    if set(files) != {"items.csv", "references-dev.csv"} or set(kit_files) != expected_kit_files:
        raise KitError("BUILD_FILE_NAME_INVALID", EXIT_DATA, "a development build report must name the kit's canonical files")
    snapshots = {}
    for name, entry in {**files, **kit_files}.items():
        path = build_dir / name
        size = entry.get("size_bytes") if isinstance(entry, dict) else None
        if name == TRAINING_FILE or snapshot_files:
            data = read_build_artifact(path)
            matches = (data is not None
                       and (not isinstance(entry, dict) or (type(size) is int and len(data) == size))
                       and hashlib.sha256(data).hexdigest() == _build_digest(entry))
            if matches:
                snapshots[name] = data
        else:
            matches = (path.is_file()
                       and (not isinstance(entry, dict) or (type(size) is int and path.stat().st_size == size))
                       and _sha256(path) == _build_digest(entry))
        if not matches:
            raise KitError("BUILD_DIGEST_MISMATCH", EXIT_DATA, f"{name} is not the file the build wrote", {"file": str(path)})
    return report, snapshots


def _preds_bytes(rows: list[list]) -> bytes:
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(PREDS_COLUMNS)
    writer.writerows(rows)
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as handle:
        handle.write(text.getvalue().encode("utf-8"))
    return buffer.getvalue()


def chance_band(rows, fraction: float) -> tuple[float, float, float]:
    """The rule `null-hypergeometric-z@1`: the mean recall a random ranking reaches, and three standard errors around it.

    `rows` holds (as_of, label). Per date with a positive, k = ceil(fraction * n), E = k/n and
    Var = k(n-k)(n-P) / (n^2 (n-1) P); the band is mean E +- 3 sqrt(sum Var) / D over the D dates."""
    counts = defaultdict(lambda: [0, 0])
    for as_of, label in rows:
        counts[as_of][0] += 1
        counts[as_of][1] += int(label)
    expected, variance = [], 0.0
    for n, positives in counts.values():
        if not positives:
            continue
        k = math.ceil(Fraction(str(fraction)) * n)
        expected.append(k / n)
        variance += k * (n - k) * (n - positives) / (n * n * (n - 1) * positives) if n > 1 else 0.0
    mean = sum(expected) / len(expected)
    half = NULL_Z * math.sqrt(variance) / len(expected)
    return mean, mean - half, mean + half


def ceiling(rows, fraction: float) -> float | None:
    """The mean, over the dates that hold a positive, of the best recall the top `fraction` can reach: min(1, k/P) for binary labels.

    `rows` holds (as_of, label)."""
    by_date = defaultdict(list)
    for as_of, label in rows:
        by_date[as_of].append(int(label))
    bests = []
    for labels in by_date.values():
        total = sum(labels)
        if total:
            top = math.ceil(Fraction(str(fraction)) * len(labels))
            bests.append(sum(sorted(labels, reverse=True)[:top]) / total)
    return sum(bests) / len(bests) if bests else None


def too_good(value: float | None, ceiling_value: float | None, threshold: float) -> bool:
    """The rule `too-good@1`: the mean recall reaches `threshold` of the mean ceiling."""
    return value is not None and ceiling_value is not None and value >= threshold * ceiling_value


def stagnates(values: list[float], runs: int, gain: float) -> bool:
    """The rule `stagnation@1`: the last `runs` counted values, in order, each fall short of the best before them by more than `gain`."""
    best, streak = None, 0
    for value in values:
        if best is None or value >= best + gain:
            best, streak = value, 0
        else:
            streak += 1
    return streak >= runs


def trainable(earlier: dt.date, at: dt.date, horizon: dt.timedelta) -> bool:
    """An Item of the date `earlier` trains the fit that scores the date `at` only if its label window has closed by `at`."""
    return earlier + horizon <= at


def _feature_row(item: dict, feature: dict, names: tuple[str, ...]) -> dict:
    try:
        values = {name: int(feature[name]) if name in ("recency_days", "frequency") else float(feature[name]) for name in names}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise KitError("FEATURE_VALUE_INVALID", EXIT_FEATURE, "selected features must hold usable finite numbers") from None
    return {**{key: item[key] for key in ("item_id", "entity_id", "as_of")}, **values}


def _check_columns(fieldnames, names: tuple[str, ...]) -> None:
    missing = sorted(set(names) - set(fieldnames or ()))
    if missing:
        raise KitError("FEATURE_NOT_IN_BUILD", EXIT_FEATURE, "the build lacks the declared features", {"features": missing})


def _panel_features(build_dir: Path, names: tuple[str, ...], eligible: tuple[dt.date, ...],
                    snapshots: dict[str, bytes] | None, partition: str) -> list[dict]:
    dates = {day.isoformat() for day in eligible}
    items = [item for item in _table(build_dir / "items.csv", snapshots)
             if item["partition"] == partition and item["mature"] == "true" and item["as_of"] in dates]
    item_ids = {item["item_id"] for item in items}
    path = build_dir / "features.csv"
    with _csv_input(path, snapshots) as stream:
        reader = csv.DictReader(stream)
        _check_columns(reader.fieldnames, names)
        by_item = {row["item_id"]: row for row in reader if row["item_id"] in item_ids}
    return [_feature_row(item, by_item[item["item_id"]], names) for item in items]


def _panel(build_dir: Path, names: tuple[str, ...], dev: tuple[dt.date, ...],
           snapshots: dict[str, bytes] | None = None) -> tuple[list[dict], list[int]]:
    """The mature Items at eligible dev dates with features and labels in the order of `items.csv`."""
    rows = _panel_features(build_dir, names, dev, snapshots, "dev")
    item_ids = {row["item_id"] for row in rows}
    labels = {row["item_id"]: int(row["label"]) for row in _table(build_dir / "references-dev.csv", snapshots) if row["item_id"] in item_ids}
    return rows, [labels[row["item_id"]] for row in rows]


def _training_only(content: bytes | None, names: tuple[str, ...], dates: tuple[dt.date, ...]) -> tuple[list[dict], list[int]]:
    if not dates:
        return [], []
    if content is None:
        raise KitError("TRAINING_BUILD_MISSING", EXIT_DATA, "the framed training-only data is missing")
    allowed = {day.isoformat() for day in dates}
    rows, labels = [], []
    with io.StringIO(content.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream)
        _check_columns(reader.fieldnames, names)
        for item in reader:
            label = item.get("label")
            if (item.get("as_of") not in allowed or item.get("item_id") != f"{item.get('entity_id')}@{item.get('as_of')}"
                    or label not in {"0", "1"}):
                raise KitError("TRAINING_BUILD_INVALID", EXIT_DATA, "the build contains a row outside the declared training-only panel")
            rows.append(_feature_row(item, item, names))
            labels.append(int(label))
    return rows, labels


def _training_examples(rows: list[dict], labels: list[int]) -> list[tuple[dt.date, dict, int]]:
    return [(dt.date.fromisoformat(row["as_of"]), row, label) for row, label in zip(rows, labels, strict=True)]


def _training_fold(examples: list[tuple[dt.date, dict, int]], at: dt.date, horizon: dt.timedelta):
    return ((row, label) for earlier, row, label in examples if trainable(earlier, at, horizon))


def report_training_rows(build_dir: Path, frame: frames.Frame) -> list[dict]:
    """Registered built-in features and labels for the single declared report fold."""
    at = frame.training_report_date
    if at is None:
        raise KitError("TRAINING_REPORT_NOT_DECLARED", EXIT_INVALID, "the frame has no declared training report date")
    _, snapshots = _checked_build(build_dir, frame, snapshot_files=True)
    names = features.BUILD_FEATURES
    earlier_dev = tuple(day for day in frame.dev if day not in frame.held_out and day < at and trainable(day, at, frame.horizon))
    rows, labels = _panel(build_dir, names, earlier_dev, snapshots)
    early_rows, early_labels = _training_only(snapshots.get(TRAINING_FILE), names, frame.training_only)
    examples = _training_examples(rows + early_rows, labels + early_labels)
    training = [{**row, "label": label} for row, label in _training_fold(examples, at, frame.horizon)]
    if not training:
        raise KitError("TRAINING_REPORT_EMPTY", EXIT_INVALID, "the declared report date has no mature training Items",
                       {"as_of": at.isoformat()})
    return training


def _untrainable_dates(frame: frames.Frame, examples: list[tuple[dt.date, dict, int]], dates: tuple[dt.date, ...]) -> set[str]:
    if not frame.exclude_untrainable_dates:
        return set()
    return {at.isoformat() for at in dates if {label for _, label in _training_fold(examples, at, frame.horizon)} != {0, 1}}


def _development_indices(frame, rows, examples):
    excluded = _untrainable_dates(frame, examples, frame.dev)
    initial = [day.isoformat() for day in frame.dev[:3] if day.isoformat() in excluded]
    if initial:
        raise KitError("INITIAL_TRAINING_UNAVAILABLE", EXIT_INVALID, "the first three dev dates require both training labels",
                       {"untrainable_initial_dates": initial})
    kept = [index for index, row in enumerate(rows) if row["as_of"] not in excluded]
    if frame.exclude_untrainable_dates and not kept:
        raise KitError("NO_TRAINABLE_DEV_DATES", EXIT_INVALID, "the framed training rule leaves no dev Items to score",
                       {"excluded_untrainable_dates": len(excluded)})
    return kept, len(excluded)


def _permuted(rows: list[dict], labels: list[int]) -> list[int]:
    """The labels shuffled within each as-of date, with the seed of the null rule."""
    rng, by_date, shuffled = random.Random(NULL_SEED), defaultdict(list), list(labels)
    for index, row in enumerate(rows):
        by_date[row["as_of"]].append(index)
    for as_of in sorted(by_date):
        values = [labels[index] for index in by_date[as_of]]
        rng.shuffle(values)
        for index, value in zip(by_date[as_of], values):
            shuffled[index] = value
    return shuffled


def _invalid_pipeline(path: Path, why: str) -> KitError:
    return KitError("PIPELINE_INVALID", EXIT_INVALID, f"{path}: {why}", {"pipeline": str(path)})


def _pipeline_declaration(path: Path, *, content: bytes | None = None) -> tuple[list[dict], tuple[str, ...]]:
    """Read candidate and feature declarations without importing the pipeline."""
    try:
        text = path.read_text(encoding="utf-8") if content is None else content.decode("utf-8")
        tree = ast.parse(text, filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as error:
        raise _invalid_pipeline(path, f"cannot be read as Python ({error})") from None
    found = [node.value for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == "CANDIDATES" for target in node.targets)]
    if not found:
        return [{}], features.declared(tree, path)
    try:
        candidates = ast.literal_eval(found[-1])
    except ValueError:
        raise _invalid_pipeline(path, "CANDIDATES must be a literal list of dicts") from None
    if not isinstance(candidates, list) or not candidates or not all(isinstance(params, dict) for params in candidates):
        raise _invalid_pipeline(path, "CANDIDATES must be a non-empty literal list of dicts")
    return candidates, features.declared(tree, path)


def _load_pipeline(path: Path):
    try:
        spec = importlib.util.spec_from_file_location(f"mlkit_pipeline_{_sha256(path)[:12]}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as error:  # the pipeline's own code: whatever it raises, the run is refused and recorded
        raise _invalid_pipeline(path, f"its import raised {type(error).__name__}: {error}") from None
    if not (callable(getattr(module, "fit", None)) and callable(getattr(module, "score", None))):
        raise _invalid_pipeline(path, "it needs fit(train, params) and score(model, rows)")
    return module


def _pipeline_scores(module, params: dict, rows: list[dict], examples: list[tuple[dt.date, dict, int]], horizon: dt.timedelta,
                     *, fitted: dict | None = None) -> list:
    """Per as-of date, a fit on the Items whose labels have closed by that date, then the scores of that date's Items, given without labels."""
    scores = [None] * len(rows)
    for at in sorted({row["as_of"] for row in rows}):
        day = dt.date.fromisoformat(at)
        train = [{**row, "label": label} for row, label in _training_fold(examples, day, horizon)]
        indices = [index for index, row in enumerate(rows) if row["as_of"] == at]
        training_dates = frozenset(row["as_of"] for row in train) if fitted is not None else None
        model = module.fit(train, params)
        if fitted is not None:
            fitted[at] = (model, training_dates)
        for index, value in zip(indices, module.score(model, [dict(rows[index]) for index in indices]), strict=True):
            scores[index] = value
    return scores


def _metric(frame: frames.Frame, rows: list[dict], labels: list[int], scores: list) -> dict:
    value, per_date = recall_at_top([(row["as_of"], row["item_id"], score, label) for row, label, score in zip(rows, labels, scores)], frame.fraction)
    return {"name": frame.values["metric"]["name"], "fraction": frame.fraction, "value": value, "per_date": per_date}


def _screen_features(workdir: Path, frame: frames.Frame, rows: list[dict], labels: list[int],
                     names: tuple[str, ...], ratio: float, build_digest: str) -> None:
    if not names or not any(labels):
        return
    ceiling_value = ceiling(((row["as_of"], label) for row, label in zip(rows, labels, strict=True)), frame.fraction)
    acknowledged = features.acknowledgements(workdir, frame.digest, build_digest)
    for name in names:
        recalls = (
            recall_at_top(
                [(row["as_of"], row["item_id"], direction * row[name], label) for row, label in zip(rows, labels, strict=True)],
                frame.fraction,
            )[0]
            for direction in (-1, 1)
        )
        recall = max((value for value in recalls if value is not None), default=None)
        if too_good(recall, ceiling_value, ratio) and name not in acknowledged:
            features.refuse_leakage(name, frame.digest, build_digest)


def _spent(workdir: Path, frame: frames.Frame) -> int:
    return sum(line.get("candidates_compared", 0) for line in registry_lines(workdir)
               if line["status"] == "counted" and line["frame_digest"] == frame.digest)


def _check_open_stops(workdir: Path) -> None:
    blocking = stops.open_stops(workdir)
    if blocking:
        raise KitError("STOP_OPEN", EXIT_OPEN_STOP, f"{', '.join(blocking)} open: a stop is resumed only by a HUMAN decision that cites it",
                       {"open_stops": blocking})


def _evaluator_pipeline_scores(candidate, declaration, names, rows, examples, horizon):
    module = _load_pipeline(candidate)
    actual_names = getattr(module, "FEATURES", features.BUILD_FEATURES)
    if not isinstance(actual_names, (list, tuple)) or tuple(actual_names) != names:
        raise KitError("FEATURES_CHANGED", EXIT_FEATURE, "the imported feature declaration differs from the screened declaration")
    if getattr(module, "CANDIDATES", [{}]) != declaration:
        raise KitError("CANDIDATES_CHANGED", EXIT_STOP, "the Candidate differs from its frozen declaration")
    return _pipeline_scores(module, declaration[0], rows, examples, horizon)


def launch_evaluator(frozen: frames.Frame, build_dir: Path, workdir: Path, private: Path, candidate: Path) -> tuple[str, str, int]:
    """Count and score the frozen reference and candidate on one shared held-out population.

    The project reading was reserved by the evaluator. Neither fit nor score receives a held-out label.
    """
    evaluator_context.require()
    gate.require(workdir, "run")
    _check_open_stops(workdir)
    declaration, names = _pipeline_declaration(candidate)
    if len(declaration) != 1:
        raise _invalid_pipeline(candidate, "a held-out reading requires one frozen parameter set")
    control_names = ("recency_days",)
    features.require_registered(workdir, tuple(dict.fromkeys((*names, *control_names))))
    ratio = features.threshold(frozen)
    report, snapshots = _checked_build(build_dir, frozen, snapshot_files=True)
    dev, dev_labels = _panel(build_dir, names, frozen.dev, snapshots)
    training_only, training_labels = _training_only(snapshots.get(TRAINING_FILE), names, frozen.training_only)
    examples = _training_examples(dev + training_only, dev_labels + training_labels)
    kept, _ = _development_indices(frozen, dev, examples)
    build_digest = frames.digest_of(report)
    _screen_features(workdir, frozen, [dev[index] for index in kept], [dev_labels[index] for index in kept], names, ratio, build_digest)
    if control_names[0] not in names:
        dev_control, control_labels = _panel(build_dir, control_names, frozen.dev, snapshots)
        _screen_features(workdir, frozen, [dev_control[index] for index in kept], [control_labels[index] for index in kept],
                         control_names, ratio, build_digest)
    excluded = _untrainable_dates(frozen, examples, frozen.held_out)
    eligible = tuple(day for day in frozen.held_out if day.isoformat() not in excluded)
    rows = _panel_features(build_dir, names, eligible, snapshots, "held_out")
    if not rows:
        raise KitError("NO_TRAINABLE_HELD_OUT_DATES", EXIT_INVALID, "the framed training rule leaves no held-out Items to score")
    control = _panel_features(build_dir, control_names, eligible, snapshots, "held_out")

    control_id, candidate_id = frames.acceptance(frozen).control_run, "r-0002"
    private.mkdir(mode=0o700)
    preds_dir = private / "preds"
    preds_dir.mkdir(mode=0o700)
    shared = {"frame_digest": frozen.digest, "kit_commit": kit_commit(), "status": "counted", "partition": "held_out",
              "time": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "dataset_sha256": _build_digest(report["files"]["items.csv"])}
    for run_id, kind, scores in (
        (control_id, "reference", [-row["recency_days"] for row in control]),
        (candidate_id, "pipeline", _evaluator_pipeline_scores(candidate, declaration, names, rows, examples, frozen.horizon)),
    ):
        preds = preds_dir / f"{run_id}.csv.gz"
        preds.write_bytes(_preds_bytes([
            [row["entity_id"], row["as_of"], "held_out", "true", "", score] for row, score in zip(rows, scores, strict=True)
        ]))
        _append(private, {**shared, "run_id": run_id, "kind": kind, "pipeline": candidate.name, "candidates_compared": int(kind == "pipeline"),
                          "preds": preds.relative_to(private).as_posix(), "preds_sha256": _sha256(preds)})
    return control_id, candidate_id, len(excluded)


def launch(frame_path: Path, build_dir: Path, workdir: Path, pipeline: Path | None = None, null: bool = False,
           *, dev_diagnostics: bool = False) -> dict:
    """Runs the reference rule (`pipeline` None) or a pipeline, or, with `null`, either under a permuted target, and returns its registry line."""
    frame = frames.load(frame_path)
    run_id = f"r-{len(registry_lines(workdir)) + 1:04d}"
    time = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    base = {"run_id": run_id, "time": time, "kind": "null" if null else "pipeline" if pipeline else "reference", "frame_digest": frame.digest}
    if null:
        base["of"] = str(pipeline) if pipeline else "reference"
    elif pipeline:
        base["pipeline"] = str(pipeline)
    try:
        gate.require(workdir, "run")
        _check_open_stops(workdir)
        if dev_diagnostics and (frame.horizon <= dt.timedelta() or set(frame.dev).intersection(frame.held_out)):
            raise KitError("DEV_DIAGNOSTICS_SCOPE", EXIT_INVALID, "diagnostics require strictly earlier fits and separate development windows")
        report, snapshots = _checked_build(build_dir, frame, snapshot_files=dev_diagnostics)
        candidates = [None]
        names = ("recency_days",)
        if pipeline:
            candidates, names = _pipeline_declaration(pipeline)
            base["code_sha256"] = _sha256(pipeline)
            base["features"] = list(names)
        if dev_diagnostics and (not pipeline or null or len(candidates) != 1 or not frame.exclude_untrainable_dates):
            raise KitError("DEV_DIAGNOSTICS_UNAVAILABLE", EXIT_INVALID,
                           "development diagnostics require the declared training policy and one counted classifier candidate")
        spent, planned = _spent(workdir, frame), 0 if null or not pipeline else len(candidates)
        if spent + planned > frame.exploration_comparisons:
            raise KitError("BUDGET_EXCEEDED", EXIT_BUDGET,
                           f"{spent} of {frame.exploration_comparisons} comparisons are spent and this run would compare {planned}",
                           {"comparisons_spent": spent, "candidates_planned": planned, "comparisons_allowed": frame.exploration_comparisons})
        features.require_registered(workdir, names)
        ratio = features.threshold(frame)
        dev, dev_labels = _panel(build_dir, names, frame.dev, snapshots if dev_diagnostics else None)
        training_only, training_labels = _training_only(snapshots.get(TRAINING_FILE), names, frame.training_only)
        pool, pool_labels = dev + training_only, dev_labels + training_labels
        examples = _training_examples(pool, pool_labels)
        kept_indices, excluded = _development_indices(frame, dev, examples)
        rows, labels = [dev[index] for index in kept_indices], [dev_labels[index] for index in kept_indices]
        if frame.exclude_untrainable_dates:
            base["excluded_untrainable_dates"] = excluded
        if null and not any(labels):
            raise KitError("NULL_METRIC_UNDEFINED", EXIT_INVALID, "the scored dev dates contain no positive label for the null metric")
        _screen_features(workdir, frame, rows, labels, names, ratio, frames.digest_of(report))
        if pipeline:
            module = _load_pipeline(pipeline)
            actual_names = getattr(module, "FEATURES", features.BUILD_FEATURES)
            if not isinstance(actual_names, (list, tuple)) or tuple(actual_names) != names:
                raise KitError("FEATURES_CHANGED", EXIT_FEATURE, "the imported feature declaration differs from the screened declaration",
                               {"pipeline": str(pipeline)})
            if dev_diagnostics and getattr(module, "DEV_DIAGNOSTICS", False) is not True:
                raise KitError("DEV_DIAGNOSTICS_UNAVAILABLE", EXIT_INVALID, "this pipeline does not declare support for development diagnostics")
    except KitError as error:
        _append(workdir, {**base, "status": "refused", "code": error.code, "message": error.message, **error.details})
        raise
    if pipeline and getattr(module, "CANDIDATES", [{}]) != candidates:
        message = f"{pipeline} declared {len(candidates)} candidates when the budget was checked, and holds others once imported"
        stop_id = stops.fire(workdir, run_id, CANDIDATES_RULE, "CANDIDATES_CHANGED", message)
        _append(workdir, {**base, "status": "stopped", "code": "CANDIDATES_CHANGED", "message": message, "stop": stop_id,
                          "candidates_declared": len(candidates)})
        raise KitError("CANDIDATES_CHANGED", EXIT_STOP, message, {"run_id": run_id, "stop": stop_id})
    if null:
        permuted = _permuted(pool, pool_labels)
        examples = _training_examples(pool, permuted)
        labels = [permuted[index] for index in kept_indices]
    fitted = {} if dev_diagnostics else None
    tried = []
    for params in candidates:
        scores = ([-row["recency_days"] for row in rows] if params is None
                  else _pipeline_scores(module, params, rows, examples, frame.horizon, fitted=fitted))
        tried.append((params, scores, _metric(frame, rows, labels, scores)))
    shared = {"kit_commit": kit_commit(), "dataset_sha256": _build_digest(report["files"]["items.csv"])}
    if null:
        return _null_line(workdir, frame, {**base, **shared}, rows, labels, tried)
    kept = max(range(len(tried)), key=lambda index: (tried[index][2]["value"] is not None, tried[index][2]["value"] or 0, -index))
    params, scores, metric = tried[kept]
    preds = workdir / "preds" / f"{run_id}.csv.gz"
    preds.parent.mkdir(parents=True, exist_ok=True)
    preds.write_bytes(_preds_bytes([[row["entity_id"], row["as_of"], "dev", "true", label, score] for row, label, score in zip(rows, labels, scores)]))
    line = {**base, "status": "counted", **shared, "candidates_compared": planned, "comparisons_spent": spent,
            "preds": preds.relative_to(workdir).as_posix(), "preds_sha256": _sha256(preds), "metric": metric,
            "ceiling": ceiling([(row["as_of"], label) for row, label in zip(rows, labels)], frame.fraction)}
    if pipeline:
        line.update(candidates=[{"params": p, "value": m["value"]} for p, _, m in tried], kept=kept)
    fired = _fired(workdir, frame, line)
    if fired:
        rule, code, message = fired[0]
        line["stop"] = stops.fire(workdir, run_id, rule, code, message)
    _append(workdir, line)
    if fired:
        raise KitError(code, EXIT_STOP, message, {"run_id": run_id, "stop": line["stop"], "rules": [rule for rule, _, _ in fired]})
    if fitted is not None:
        from mlkit import diagnostics

        path = diagnostics.write(workdir, run_id, frame, names, rows, labels, scores, fitted)
        return {**line, "dev_diagnostics": str(path)}
    return line


def _fired(workdir: Path, frame: frames.Frame, line: dict) -> list[tuple[str, str, str]]:
    """The stop rules of the frame that this counted run fires, in the order too good, stagnation, budget reached."""
    value, fired = line["metric"]["value"], []
    if too_good(value, line["ceiling"], frame.too_good):
        fired.append((TOO_GOOD_RULE, "TOO_GOOD", f"{line['run_id']} scores {value}, at least {frame.too_good} of the ceiling {line['ceiling']:.4f}: too good to trust"))
    history = [earlier["metric"]["value"] for earlier in registry_lines(workdir) if earlier["status"] == "counted"
               and earlier["frame_digest"] == frame.digest and earlier["kind"] != "null" and earlier["metric"]["value"] is not None]
    if value is not None and stagnates(history + [value], frame.stagnation_runs, frame.stagnation_gain):
        fired.append((STAGNATION_RULE, "STAGNATION",
                      f"{frame.stagnation_runs} counted runs in a row without a gain of {frame.stagnation_gain} over the best"))
    if frame.budget_reached and line["candidates_compared"] and line["comparisons_spent"] + line["candidates_compared"] >= frame.exploration_comparisons:
        fired.append((BUDGET_RULE, "BUDGET_REACHED", f"{line['run_id']} spends the last of the {frame.exploration_comparisons} comparisons of the budget"))
    return fired


def _null_line(workdir: Path, frame: frames.Frame, base: dict, rows: list[dict], labels: list[int], tried: list) -> dict:
    """Records the null run; it stops (exit 3) when a candidate scores outside the chance band."""
    expected, low, high = chance_band([(row["as_of"], label) for row, label in zip(rows, labels)], frame.fraction)
    metrics = [metric for _, _, metric in tried]
    passed = all(metric["value"] is not None and low <= metric["value"] <= high for metric in metrics)
    farthest = max(metrics, key=lambda metric: abs((metric["value"] if metric["value"] is not None else math.inf) - expected))
    line = {**base, "status": "passed" if passed else "stopped", "candidates_compared": 0, "metric": farthest,
            "null": {"rule": NULL_RULE, "seed": NULL_SEED, "expected": expected, "low": low, "high": high, "passed": passed,
                     "values": [metric["value"] for metric in metrics]}}
    message = f"under a permuted target the run scores {farthest['value']}, outside the chance band [{low:.4f}, {high:.4f}]: it learns from noise"
    if not passed:
        line["code"] = "NULL_NOT_AT_CHANCE"
        line["stop"] = stops.fire(workdir, base["run_id"], NULL_RULE, "NULL_NOT_AT_CHANCE", message)
    _append(workdir, line)
    if not passed:
        raise KitError("NULL_NOT_AT_CHANCE", EXIT_STOP, message, {"run_id": base["run_id"], "null": line["null"], "stop": line["stop"]})
    return line
