"""The download of the twin against `data.lock.json`, with the network replaced by a fake. Offline; no model call."""

import hashlib
import io
import json
import zipfile

import pytest

from mlkit import fetch
from twin import MEMBER, cli


class Served:
    """Stands for `fetch.open_url`: serves one archive and counts the requests."""

    def __init__(self, body: bytes):
        self.body, self.urls = body, []

    def __call__(self, url):
        self.urls.append(url)
        return io.BytesIO(self.body)


def archive_of(member_bytes: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(MEMBER, member_bytes)
    return buffer.getvalue()


@pytest.fixture
def remote(tmp_path, monkeypatch):
    member = b"the twin, made up"
    body = archive_of(member)
    lock = {"schema_version": "data-sources/1", "sources": [{
        "dataset_id": "synthetic", "download_url": "https://example.invalid/twin.zip",
        "archive_sha256": hashlib.sha256(body).hexdigest(), "member": MEMBER, "local_path": MEMBER,
        "sha256": hashlib.sha256(member).hexdigest(), "size_bytes": len(member), "license": "CC-BY-4.0"}]}
    (tmp_path / "data.lock.json").write_text(json.dumps(lock), encoding="utf-8")
    served = Served(body)
    monkeypatch.setattr(fetch, "open_url", served)
    return {"lock": tmp_path / "data.lock.json", "data": tmp_path / "data", "served": served, "member": member, "lockdoc": lock}


def fetch_cli(remote):
    return cli("fetch", "--lock", remote["lock"], "--data-dir", remote["data"])


def test_the_twin_is_downloaded_once_and_checked_against_the_lock(remote):
    assert fetch_cli(remote)[0] == 0
    assert (remote["data"] / MEMBER).read_bytes() == remote["member"]
    assert fetch_cli(remote)[0] == 0
    assert remote["served"].urls == ["https://example.invalid/twin.zip"]


def test_an_archive_whose_digest_is_not_the_lock_s_is_refused_and_nothing_is_published(remote):
    remote["served"].body = archive_of(b"another file")
    code, printed = fetch_cli(remote)
    assert (code, printed["code"]) == (6, "DATA_DIGEST_MISMATCH")
    assert not remote["data"].exists() or list(remote["data"].iterdir()) == []


def test_a_file_in_place_that_differs_from_the_lock_is_refused_without_a_download(remote):
    remote["data"].mkdir()
    (remote["data"] / MEMBER).write_bytes(b"edited")
    assert fetch_cli(remote)[1]["code"] == "DATA_DIGEST_MISMATCH"
    assert remote["served"].urls == []


def test_a_failed_download_is_a_coded_refusal(remote, monkeypatch):
    def unreachable(url):
        raise OSError("no route")
    monkeypatch.setattr(fetch, "open_url", unreachable)
    assert fetch_cli(remote) [0:1] == (6,)
    assert fetch_cli(remote)[1]["code"] == "DOWNLOAD_FAILED"
