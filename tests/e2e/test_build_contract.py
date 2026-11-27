"""The builder's metadata in the pinned ranking contract and a file-keyed Hypotrail manifest."""

import hashlib
import json

import jsonschema

from e2e_support import EXAMPLES, hypotrail


def test_the_build_matches_the_pinned_contract_and_a_declared_manifest(built, tmp_path):
    contract = EXAMPLES.parent / "src/hypotrail/ml/contracts/ml-scores-1/ranking-build.schema.json"
    schema = json.loads(contract.read_text(encoding="utf-8"))
    build = json.loads((built / "build.json").read_text(encoding="utf-8"))
    errors = [(error.validator, list(error.path)) for error in jsonschema.Draft202012Validator(schema).iter_errors(build)]
    assert not errors

    directory = tmp_path / "metadata-probe"
    directory.mkdir()
    notice = b"This fixture checks metadata for the public twin.\n"
    (directory / "NOTICE").write_bytes(notice)
    common = {
        "as_of": build["label_cutoff"],
        "license": "Public twin notice fixture",
        "notice": "NOTICE",
        "notice_sha256": hashlib.sha256(notice).hexdigest(),
    }
    sources = []
    for name in ("items.csv", "references-dev.csv"):
        content = (built / name).read_bytes()
        sources.append({
            **common, "dataset_id": name,
            "sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content),
        })
    manifest = {"schema_version": "data-manifest/1", "sources": sources}
    (directory / "data-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    verified = hypotrail("data", "verify", "--workload", directory.name, "--examples-dir", tmp_path)
    declared = {
        source["dataset_id"]: {"sha256": source["sha256"], "size_bytes": source["size_bytes"]}
        for source in verified["datasets"]
    }
    assert declared == build["files"]
