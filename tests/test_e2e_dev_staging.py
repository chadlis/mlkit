"""The native ranking proof stages a development-only build outside Git."""

import hashlib
import json

import pytest

from e2e import e2e_support
from e2e.e2e_support import WORKLOAD, stage_dev_workload


def _file_metadata(content):
    return {"sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)}


def test_stages_only_declared_development_files_and_binds_the_build_manifest(tmp_path):
    source = tmp_path / "kit" / "build"
    source.mkdir(parents=True)
    files = {"items.csv": b"synthetic item rows\n", "references-dev.csv": b"synthetic development References\n"}
    for name, content in files.items():
        (source / name).write_bytes(content)
    build = {"label_cutoff": "2011-12-10", "files": {name: _file_metadata(data) for name, data in files.items()}}
    metadata = json.dumps(build).encode()
    (source / "build.json").write_bytes(metadata)
    (source / "references-held_out.csv").symlink_to(source / "never-open-this-synthetic-path")
    (source / "training.csv").symlink_to(source / "training-only-is-local-to-the-kit")

    examples, private_build = stage_dev_workload(source, tmp_path / "scratch")

    assert private_build.stat().st_mode & 0o777 == 0o700
    assert {path.name for path in private_build.iterdir()} == {*files, "build.json"}
    for name, content in files.items():
        assert (private_build / name).read_bytes() == content
    assert (private_build / "build.json").read_bytes() == metadata
    workload = examples / WORKLOAD
    manifest = json.loads((workload / "data-manifest.json").read_bytes())
    assert manifest["schema_version"] == "data-manifest/1"
    assert {
        source["dataset_id"]: {field: source[field] for field in ("sha256", "size_bytes")}
        for source in manifest["sources"]
    } == {**build["files"], "build.json": _file_metadata(metadata)}
    for entry in manifest["sources"]:
        assert entry["notice_sha256"] == hashlib.sha256((workload / entry["notice"]).read_bytes()).hexdigest()
    assert json.loads((workload / "workload.json").read_bytes())["track"] == "ranking"


def test_rejects_protected_sources_in_the_development_manifest_before_copying(tmp_path):
    source = tmp_path / "kit" / "build"
    source.mkdir(parents=True)
    build = {"files": {name: {} for name in ("items.csv", "references-dev.csv", "references-held_out.csv")}}
    (source / "build.json").write_text(json.dumps(build), encoding="utf-8")

    with pytest.raises(ValueError, match="only items.csv and references-dev.csv"):
        stage_dev_workload(source, tmp_path / "scratch")

    assert not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("redirected", ["build.json", "items.csv", "references-dev.csv"])
@pytest.mark.parametrize("link", ["symbolic", "hard"])
def test_refuses_redirected_development_files_before_staging(tmp_path, redirected, link):
    source = tmp_path / "build"
    source.mkdir()
    files = {"items.csv": b"synthetic items", "references-dev.csv": b"synthetic dev References"}
    build = {"label_cutoff": "2011-12-10", "files": {name: _file_metadata(data) for name, data in files.items()}}
    for name, content in {**files, "build.json": json.dumps(build).encode()}.items():
        file = source / name
        if name == redirected:
            target = tmp_path / "synthetic-protected-file"
            target.write_bytes(content)
            if link == "symbolic":
                file.symlink_to(target)
            else:
                file.hardlink_to(target)
        else:
            file.write_bytes(content)

    with pytest.raises(ValueError, match="regular development build file"):
        stage_dev_workload(source, tmp_path / "scratch")

    assert not (tmp_path / "scratch").exists()


def test_refuses_a_redirected_source_directory(tmp_path):
    actual = tmp_path / "actual"
    actual.mkdir()
    redirected = tmp_path / "build"
    redirected.symlink_to(actual, target_is_directory=True)
    with pytest.raises(ValueError, match="regular development build directory"):
        stage_dev_workload(redirected, tmp_path / "scratch")

    assert not (tmp_path / "scratch").exists()


def _synthetic_build(source):
    source.mkdir(parents=True)
    files = {"items.csv": b"synthetic items", "references-dev.csv": b"synthetic References"}
    build = {"label_cutoff": "2011-12-10", "files": {name: _file_metadata(data) for name, data in files.items()}}
    for name, content in {**files, "build.json": json.dumps(build).encode()}.items():
        (source / name).write_bytes(content)
    return files


def test_all_build_reads_stay_with_the_original_opened_directory(tmp_path, monkeypatch):
    source = tmp_path / "build"
    files = _synthetic_build(source)
    read = e2e_support.read_build_artifact

    def replace_after_manifest(path, **kwargs):
        content = read(path, **kwargs)
        if path.name == "build.json":
            source.rename(tmp_path / "displaced")
            source.mkdir()
            for name in files:
                (source / name).write_bytes(b"synthetic replacement bytes")
        return content

    monkeypatch.setattr(e2e_support, "read_build_artifact", replace_after_manifest)
    _, staged = stage_dev_workload(source, tmp_path / "scratch")

    assert {name: (staged / name).read_bytes() for name in files} == files


def test_refuses_an_aliased_source_directory_parent(tmp_path):
    actual = tmp_path / "actual"
    _synthetic_build(actual / "build")
    alias = tmp_path / "alias"
    alias.symlink_to(actual, target_is_directory=True)

    with pytest.raises(ValueError, match="regular development build directory"):
        stage_dev_workload(alias / "build", tmp_path / "scratch")

    assert not (tmp_path / "scratch").exists()
