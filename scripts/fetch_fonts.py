#!/usr/bin/env python3
"""Fetch free lettering faces from Google Fonts and report what they can actually set.

    python3 scripts/fetch_fonts.py [--dir assets/fonts]

All of these are OFL or Apache licensed, so they can ship with the project. The list is chosen
for comic lettering rather than for reading: display faces, brush and marker hands, rounded
sans, heavy condensed — the shapes a balloon uses.

The point of the script is not the download, it is the **coverage check**. Most display faces on
Google Fonts are Latin-only, and PIL does not complain about a missing glyph: it draws a blank.
A Ukrainian page set in a Latin-only face therefore renders as a balloon full of gaps that looks
like a layout bug, not a font one. So every downloaded face is asked to draw the letters that
break first — Ї, І, Є, Ґ and their lowercase, plus the apostrophe — and its verdict is recorded
beside it. Anything that fails is kept but marked, because it is still fine for an English page.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# family -> weight to fetch. Grouped by the job each does in a balloon.
FAMILIES = {
    # comic / hand lettering
    "Bangers": 400, "Luckiest Guy": 400, "Permanent Marker": 400, "Comic Neue": 700,
    "Patrick Hand": 400, "Architects Daughter": 400, "Gloria Hallelujah": 400,
    "Shadows Into Light": 400, "Indie Flower": 400, "Rock Salt": 400,
    # hands that carry Cyrillic
    "Caveat": 700, "Amatic SC": 700, "Neucha": 400, "Marck Script": 400, "Bad Script": 400,
    "Pacifico": 400, "Underdog": 400, "Ruslan Display": 400,
    # rounded and display
    "Baloo 2": 700, "Fredoka": 600, "Bungee": 400, "Chewy": 400, "Titan One": 400,
    # heavy condensed, for shouts
    "Anton": 400, "Oswald": 700, "Archivo Black": 400, "Alfa Slab One": 400,
    # workhorse sans with wide coverage
    "Rubik": 700, "PT Sans": 700, "Montserrat": 700,
    # display and comic faces that carry Cyrillic — the scarce combination. Latin-only display
    # faces are plentiful on Google Fonts; these are the ones a Ukrainian page can actually use.
    "Balsamiq Sans": 700, "Comfortaa": 700, "Yeseva One": 400, "Play": 700, "Exo 2": 700,
    "Alumni Sans": 700, "Unbounded": 700, "Kelly Slab": 400, "Press Start 2P": 400,
    "Podkova": 700, "Stalinist One": 400, "Tenor Sans": 400, "Jost": 700, "Manrope": 800,
}

UKR = "ЇІЄҐїієґ’"
LAT = "HAMBURGEFONTIV"
UA_LEGACY = "Mozilla/4.0"     # a modern UA gets woff2 back, which PIL cannot read


def ttf_url(family: str, weight: int) -> str | None:
    q = family.replace(" ", "+")
    url = f"https://fonts.googleapis.com/css2?family={q}:wght@{weight}"
    req = urllib.request.Request(url, headers={"User-Agent": UA_LEGACY})
    try:
        css = urllib.request.urlopen(req, timeout=30).read().decode()
    except Exception:
        # Families with a single weight reject the :wght@ axis.
        req = urllib.request.Request(f"https://fonts.googleapis.com/css2?family={q}",
                                     headers={"User-Agent": UA_LEGACY})
        try:
            css = urllib.request.urlopen(req, timeout=30).read().decode()
        except Exception:
            return None
    m = re.findall(r"url\((https://[^)]+\.ttf)\)", css)
    return m[-1] if m else None


def covers(path: str, chars: str) -> bool:
    """Can this face draw these characters? Answered from its character map.

    The obvious test — render the glyph, look for ink — is the one that fails. An unmapped
    codepoint renders as .notdef, and in most display faces .notdef is a drawn rectangle, so the
    ink test passes every font for every character. It reported Bangers, Comic Neue, Anton,
    Baloo 2, Fredoka, Bungee, Archivo Black and Alfa Slab One as Ukrainian-capable; a specimen
    sheet of the twenty "passing" faces showed eight rows of tofu. The cmap does not guess.
    """
    from bubble_placer.typeface import can_set
    return can_set(path, chars)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="assets/fonts")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)

    report = []
    for fam, wt in FAMILIES.items():
        dest = os.path.join(a.dir, fam.replace(" ", "") + ".ttf")
        if not os.path.exists(dest):
            u = ttf_url(fam, wt)
            if not u:
                print(f"  ! {fam}: no ttf offered")
                continue
            try:
                data = urllib.request.urlopen(
                    urllib.request.Request(u, headers={"User-Agent": UA_LEGACY}), timeout=60).read()
            except Exception as e:
                print(f"  ! {fam}: {type(e).__name__}")
                continue
            with open(dest, "wb") as f:
                f.write(data)
        ok_lat, ok_ukr = covers(dest, LAT), covers(dest, UKR)
        report.append({"family": fam, "path": dest, "latin": ok_lat, "ukrainian": ok_ukr})
        print(f"  {'UKR' if ok_ukr else '   '} {'lat' if ok_lat else '   '}  {fam}")

    with open(os.path.join(a.dir, "coverage.json"), "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    n_ukr = sum(1 for r in report if r["ukrainian"])
    print(f"\n{len(report)} faces, {n_ukr} can set Ukrainian -> {a.dir}/coverage.json")


if __name__ == "__main__":
    main()
