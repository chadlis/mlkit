"""Write the Data station's training-only table report inside the ignored run directory."""

from pathlib import Path
from tempfile import TemporaryDirectory

from mlkit import gate, run
from mlkit.features import BUILD_FEATURES
from mlkit.frame import Frame


def write(frame: Frame, build_dir: Path, workdir: Path) -> dict:
    gate.require(workdir, "run")
    training = run.report_training_rows(build_dir, frame)
    from pandas import DataFrame
    from skrub import TableReport

    columns = ["as_of", *BUILD_FEATURES, "label"]
    html = TableReport(DataFrame(training, columns=columns)).html()
    path = workdir / "experiments" / "training-table.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(html, encoding="utf-8")
        temporary.replace(path)
    return {"as_of": frame.training_report_date.isoformat(), "training_items": len(training), "path": str(path)}
