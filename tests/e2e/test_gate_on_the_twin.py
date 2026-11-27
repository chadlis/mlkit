"""The gate on a clone with no answers: while a blocking development question has no owner answer, `mlkit run` exits 7 before it reads a build. Kit only; no Hypotrail."""

import json

from e2e_support import clone, gate_closed, kit_raw


def test_run_exits_7_while_the_development_gate_is_closed(tmp_path_factory):
    work = clone(tmp_path_factory)
    (work / "answers.yaml").write_text("answers: []\n", encoding="utf-8")
    assert gate_closed(work)
    done = kit_raw("run", "--reference", "--json", cwd=work)
    assert (done.returncode, json.loads(done.stdout)["code"]) == (7, "GATE_BLOCKED"), done.stdout
