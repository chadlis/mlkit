"""Download of the twin against `data.lock.json`."""

import urllib.request


def open_url(url: str):
    return urllib.request.urlopen(url, timeout=60)
