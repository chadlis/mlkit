"""The committed gate on a clone of the kit: while a blocking question has no HUMAN answer, `mlkit run` exits 7 before it reads a build. Kit only; no Hypotrail."""

import json

import pytest

from e2e_support import gate_closed, kit_raw


def test_run_exits_7_while_the_committed_gate_is_closed(kit_clone):
    if not gate_closed(kit_clone):
        pytest.skip("the gate is open: the owner has answered its questions")
    done = kit_raw("run", "--reference", "--json", cwd=kit_clone)
    assert (done.returncode, json.loads(done.stdout)["code"]) == (7, "GATE_BLOCKED"), done.stdout
