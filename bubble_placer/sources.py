"""Which corpus a page came from, and what that implies.

Source is encoded in the page filename prefix so every stage — labelling, cleaning, sampling,
reporting — agrees without a side-channel database.

`diverse` is the field that matters for reading the numbers. Two of these corpora are a single
artist, and a metric computed on a single artist measures how well we match that artist's
lettering habits, not how well the task is solved. The report must say so rather than average
it away.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    diverse: bool      # many artists/letterers? if not, its score is not a generalisation claim
    showable: bool     # may crops of this appear in a report that gets shared?
    headline: bool     # counted in the top-line craft number?
    rtl: bool = False  # right-to-left reading order (manga); decides what "before" means
    note: str = ""


SOURCES = {
    "golden": Source("golden", "golden age (archive.org)", True, True, True,
                     note="public domain, many studios; B/W-era lettering conventions"),
    "m109": Source("m109", "Manga109-s", True, True, False, rtl=True,
                   note="human GT, real face boxes; right-to-left manga — cross-domain check only"),
    "wt": Source("wt", "webtoon (private, not distributed)", False, False, True,
                 note="vertical scroll format, but ONE series — format test, not a benchmark"),
    "gz": Source("gz", "single-artist colour (private, not distributed)", False, False, True,
                 note="target style: colour, digital lettering, glow — but ONE artist"),
    "own": Source("own", "our own renders", False, False, False,
                  note="no lettering, so no ground truth — and no erasure, so zero leak by "
                  "construction: the honest final check, judged by eye"),
}

DEFAULT = SOURCES["golden"]


def source_of(stem: str) -> Source:
    """Map a page id to its corpus. Prefix wins; anything unprefixed is the golden-age default."""
    for key, src in SOURCES.items():
        if key != "golden" and stem.startswith(key + "-"):
            return src
    return DEFAULT
