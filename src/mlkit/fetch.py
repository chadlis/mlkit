"""Download of the twin against `data.lock.json`, in the form of Hypotrail's `data-sources/1` locks.

The file is downloaded once: a file already in place is checked and left as it is, or refused when it differs. A download
goes to a temporary file next to its destination; the archive and its member are checked against the lock's digests,
and only then is the member published by a rename. Nothing is committed: `data/` is ignored by git.
"""

import hashlib
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from mlkit.errors import EXIT_DATA, EXIT_INVALID, KitError

CHUNK = 1 << 20
ARCHIVE_CAP_BYTES = 256 * 1024 * 1024


def open_url(url: str):
    """The only network access of the kit. Tests replace it."""
    request = urllib.request.Request(url, headers={"User-Agent": "mlkit-fetch"})
    return urllib.request.urlopen(request, timeout=60)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_lock(lock_path: Path) -> dict:
    """The one source of the lock."""
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        [source] = lock["sources"]
        for key in ("download_url", "archive_sha256", "member", "local_path", "sha256"):
            if not isinstance(source.get(key), str) or not source[key]:
                raise ValueError(key)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise KitError("LOCK_INVALID", EXIT_INVALID, f"{lock_path} is not a lock with one source: {error}", {"lock": str(lock_path)}) from None
    if Path(source["local_path"]).is_absolute() or ".." in Path(source["local_path"]).parts:
        raise KitError("LOCK_INVALID", EXIT_INVALID, "local_path must stay inside the data directory", {"local_path": source["local_path"]})
    return source


def _mismatch(what: str, path: str, expected: str, actual: str) -> KitError:
    return KitError("DATA_DIGEST_MISMATCH", EXIT_DATA, f"{what} differs from the lock: nothing was published",
                    {"file": path, "expected_sha256": expected, "actual_sha256": actual})


def fetch(lock_path: Path, data_dir: Path) -> Path:
    """The path of the twin's file under `data_dir`, downloaded first if it is not there."""
    source = read_lock(lock_path)
    target = data_dir / source["local_path"]
    if target.exists():
        actual = sha256_file(target)
        if actual != source["sha256"]:
            raise _mismatch("the file in place", str(target), source["sha256"], actual)
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir, prefix=".fetch-") as scratch:
        archive = Path(scratch) / "archive.zip"
        _download(source["download_url"], archive)
        actual = sha256_file(archive)
        if actual != source["archive_sha256"]:
            raise _mismatch("the downloaded archive", source["download_url"], source["archive_sha256"], actual)
        member = Path(scratch) / "member"
        try:
            with zipfile.ZipFile(archive) as opened, opened.open(source["member"]) as inside, member.open("wb") as out:
                for chunk in iter(lambda: inside.read(CHUNK), b""):
                    out.write(chunk)
        except (KeyError, zipfile.BadZipFile) as error:
            raise KitError("ARCHIVE_INVALID", EXIT_DATA, f"the archive has no readable {source['member']}: {error}", {"member": source["member"]}) from None
        actual = sha256_file(member)
        if actual != source["sha256"]:
            raise _mismatch("the archive's member", source["member"], source["sha256"], actual)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(member, target)
    return target


def _download(url: str, out: Path) -> None:
    received = 0
    try:
        with open_url(url) as response, out.open("wb") as handle:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                received += len(chunk)
                if received > ARCHIVE_CAP_BYTES:
                    raise OSError(f"more than {ARCHIVE_CAP_BYTES} bytes")
                handle.write(chunk)
    except OSError as error:
        raise KitError("DOWNLOAD_FAILED", EXIT_DATA, f"the download failed: {error}", {"url": url}) from None
