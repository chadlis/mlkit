"""A streaming reader of the twin's .xlsx, standard library only: each sheet in workbook order, each row as text by header.

It reads what the twin holds: shared strings (`t="s"`), formula text (`t="str"`) and numbers. A date is a number (days
since 1899-12-30); turning it into a time is the builder's.
"""

import posixpath
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from pathlib import Path

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELATION = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
PACKAGE = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _column(reference: str) -> int:
    index = 0
    for letter in reference.rstrip("0123456789"):
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    strings = []
    for _, element in ET.iterparse(archive.open("xl/sharedStrings.xml")):
        if element.tag == MAIN + "si":
            strings.append("".join(text.text or "" for text in element.iter(MAIN + "t")))
            element.clear()
    return strings


def _sheets(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    targets = {
        relation.get("Id"): relation.get("Target")
        for relation in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels")).iter(PACKAGE + "Relationship")
    }
    sheets = []
    for sheet in ET.fromstring(archive.read("xl/workbook.xml")).iter(MAIN + "sheet"):
        target = targets[sheet.get(RELATION)]
        path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
        sheets.append((sheet.get("name"), path))
    return sheets


def read_sheets(path: Path, last_first: bool = False) -> Iterator[tuple[str, Iterator[dict[str, str | None]]]]:
    """(sheet name, rows), in workbook order or, with `last_first`, the last sheet first; read each sheet's rows before the next.

    A row maps each header to its cell's text, or None for an empty cell."""
    with zipfile.ZipFile(path) as archive:
        strings = _shared_strings(archive)
        sheets = _sheets(archive)
        for name, member in reversed(sheets) if last_first else sheets:
            yield name, _rows(archive, member, strings)


def _rows(archive: zipfile.ZipFile, member: str, strings: list[str]) -> Iterator[dict[str, str | None]]:
    header = None
    for _, element in ET.iterparse(archive.open(member)):
        if element.tag != MAIN + "row":
            continue
        cells: dict[int, str] = {}
        for cell in element.iter(MAIN + "c"):
            value = cell.find(MAIN + "v")
            if value is None or value.text is None:
                continue
            cells[_column(cell.get("r"))] = strings[int(value.text)] if cell.get("t") == "s" else value.text
        element.clear()
        if header is None:
            header = [cells.get(index) for index in range(max(cells) + 1)] if cells else []
            continue
        yield {name: cells.get(index) for index, name in enumerate(header)}
