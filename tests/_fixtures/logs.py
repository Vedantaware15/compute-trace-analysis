"""Reads back what CTA logs inside a block."""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import json
import pathlib
import tempfile
from typing import Any

from cta import log


class Records(list[dict[str, Any]]):
    """The records of a log file, in order."""

    def of(self, event: str) -> list[dict[str, Any]]:
        """Returns the records of one event."""
        return [record for record in self if record["event"] == event]

    def data(self, event: str) -> dict[str, Any]:
        """Returns the fields of the only record of an event."""
        (record,) = self.of(event)
        fields: dict[str, Any] = record["data"]
        return fields


def read(path: pathlib.Path) -> Records:
    """Returns the records in a log file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return Records(json.loads(line) for line in lines)


@contextlib.contextmanager
def recorded() -> Iterator[Records]:
    """Yields a list that holds the block's records once it has ended."""
    records = Records()
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "log.jsonl"
        try:
            with log.configure("off", file=path):
                yield records
        finally:
            records.extend(read(path))
