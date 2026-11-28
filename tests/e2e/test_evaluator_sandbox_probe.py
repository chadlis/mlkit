"""The production Candidate container sees only synthetic data supplied by its trusted worker."""

import datetime as dt
import os
import socket


def test_candidate_cannot_observe_host_files_token_fds_or_network(tmp_path, monkeypatch, capfd):
    from mlkit.evaluator_sandbox import score

    sentinel = tmp_path / "private"
    sentinel.write_text("synthetic host input")
    monkeypatch.setenv("MLKIT_SYNTHETIC_PRIVATE", "synthetic host environment")
    candidate = tmp_path / "probe.py"
    with sentinel.open() as stream, socket.socket() as server:
        os.set_inheritable(stream.fileno(), True)
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        candidate.write_text(f"""\
import os
import socket
from sklearn.dummy import DummyClassifier
from mlkit.baselines import fit_classifier

FEATURES = ["frequency"]
CANDIDATES = [{{}}]
assert "MLKIT_SYNTHETIC_PRIVATE" not in os.environ
assert not os.path.exists({str(sentinel)!r})
assert not os.path.exists("/var/run/docker.sock")
assert {{interface for _, interface in socket.if_nameindex()}} == {{"lo"}}
assert callable(fit_classifier) and callable(DummyClassifier)
try:
    inherited = os.readlink("/proc/self/fd/{stream.fileno()}")
except OSError:
    inherited = None
assert inherited != {str(sentinel)!r}
try:
    socket.create_connection(("127.0.0.1", {port}), timeout=1).close()
except OSError:
    pass
else:
    raise AssertionError("the host network was reachable")

def fit(train, params):
    assert train[0]["label"] == 1

def score(model, rows):
    assert rows[0]["item_id"] == "synthetic held-out identifier"
    assert "label" not in rows[0]
    print("private stdout", rows[0]["item_id"])
    os.write(1, b"private raw stdout")
    os.write(2, b"private stderr")
    return [0.75]
""")
        start, end = dt.date(2011, 1, 1), dt.date(2011, 2, 1)
        training = {"entity_id": "training", "item_id": "training marker", "as_of": start.isoformat(), "frequency": 1}
        held_out = {"entity_id": "protected", "item_id": "synthetic held-out identifier", "as_of": end.isoformat(), "frequency": 2}
        assert score(candidate, [{}], ("frequency",), [held_out], [(start, training, 1)], dt.timedelta(days=30)) == [0.75]
    stdout, stderr = capfd.readouterr()
    assert stdout == stderr == ""
