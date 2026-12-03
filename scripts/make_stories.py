#!/usr/bin/env python3
"""Compose N four-panel stories combinatorially, for generation with comic4.py.

    python3 scripts/make_stories.py --n 40

Deliberately **no dialogue in the prompts**. The point of this corpus is art that has never been
lettered — that is what makes it a zero-leak test bed, both for judging a placer by eye and for
measuring erase quality against a real original. Asking the model for balloons would put its own
(and, as measured, mis-attributed) lettering into the ground truth.

Each character description carries a distinctive prop, because consistency across panels here
comes only from repeating the text: the lighthouse keeper's brass compass held across four
panels while a purely feature-based description drifted.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "stories", "gen")

CHARACTERS = [
    ("mara", "MARA, a 34-year-old courier with a shaved head and a jagged scar through one "
             "eyebrow, olive skin, worn red bomber jacket, a battered brass whistle on a chain"),
    ("iva", "IVA, a 19-year-old botanist in a patched green raincoat, freckled, copper braid "
            "over one shoulder, round wire glasses, always carrying a cracked terracotta pot"),
    ("teo", "TEO, a 50-year-old night baker, heavyset, flour-dusted forearms, thick grey "
            "moustache, blue apron with a burn mark, a small silver bell clipped to his belt"),
    ("nils", "NILS, a 27-year-old radio engineer, lanky, ash-blond undercut, thin scar on his "
             "chin, oversized fisherman's knit, orange foam headphones around his neck"),
    ("odile", "ODILE, a 60-year-old retired diver, deeply tanned lined face, white cropped hair, "
              "faded navy peacoat, a shark tooth pendant on a leather cord"),
    ("bo", "BO, a 12-year-old kid with a gap-toothed grin, mismatched socks, yellow rain boots, "
           "an oversized denim jacket covered in enamel pins, a plastic dinosaur in one pocket"),
    ("suri", "SURI, a 41-year-old cartographer, dark bob with a blunt fringe, tortoiseshell "
             "glasses pushed up, a mustard cardigan, a rolled map tube slung across her back"),
    ("kem", "KEM, a 30-year-old street mechanic, buzzcut with a lightning shave line, grease on "
            "both cheeks, sleeveless coveralls, a chunky orange multitool on a belt loop"),
]

SETTINGS = [
    ("market", "a crowded covered market at midday, hanging lamps, crates of fruit, steam"),
    ("rooftop", "a flat city rooftop at dusk, water tanks and aerials, distant skyline"),
    ("tunnel", "a tiled service tunnel lit by strip lights, puddles, painted pipe markings"),
    ("shore", "a cold pebble shore under low cloud, breakwater, gulls, salt spray"),
    ("library", "a cramped municipal library after hours, tall stacks, one desk lamp lit"),
    ("garage", "a cluttered repair garage, tools on pegboard, one car on a lift, oil stains"),
    ("greenhouse", "a humid glasshouse full of overgrown plants, condensation on the panes"),
    ("station", "an empty commuter platform at night, tiled walls, a flickering sign"),
]

STYLES = [
    "comic book art, clean bold ink lines, flat cel shading",
    "comic book art, heavy ink shadows, limited teal and orange palette",
    "graphic novel art, loose brush inking, muted earth palette, grainy texture",
    "comic art, fine hatching, high contrast black and white with one spot colour",
]

# Four-beat shapes. Each beat says what happens and how it is framed; the placer will later have
# to letter these, so a mix of crowded and empty panels matters more than plot.
BEATS = [
    ["Establishing wide shot of {setting}, no people, quiet and still.",
     "Medium shot: {name} arrives and stops, noticing something off-frame, alert posture.",
     "Close-up of {name}'s face reacting, half in shadow.",
     "Wide shot: {name} walks away from camera into {setting}, small in the frame."],
    ["Medium shot: {name} working intently with both hands, cluttered foreground.",
     "Over-the-shoulder shot of what {name} is looking at, hands entering frame.",
     "Wide shot: {name} steps back, arms crossed, surveying the space.",
     "Close-up: {name} smiles faintly, one eyebrow raised."],
    ["Low angle: {name} runs through {setting}, motion blur, urgent.",
     "Wide shot: {name} skids to a halt at an obstacle, dust kicked up.",
     "Close-up of {name}'s hands gripping something tightly.",
     "High angle wide shot: {name} sits down heavily, exhausted, {setting} around them."],
    ["Wide establishing shot of {setting} in rain, no people.",
     "Medium shot: {name} shelters under an overhang, shoulders hunched, breath visible.",
     "Two-shot: {name} turns to face someone entering the frame from the left.",
     "Close-up: {name} laughs, rain on their face, guard down."],
    ["Close-up: {name}'s hands opening a small container.",
     "Medium shot: {name} stares at what is inside, lit from below.",
     "Wide shot: {name} alone in {setting}, holding the container at their side.",
     "Extreme close-up of {name}'s eyes, decision made."],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    combos = list(itertools.product(range(len(CHARACTERS)), range(len(SETTINGS)),
                                    range(len(BEATS))))
    rng = random.Random(a.seed)
    rng.shuffle(combos)

    made = []
    for i, (ci, si, bi) in enumerate(combos[:a.n]):
        key, ch = CHARACTERS[ci]
        skey, setting = SETTINGS[si]
        name = ch.split(",")[0]
        panels = []
        for beat in BEATS[bi]:
            text = beat.format(name=name, setting=setting)
            # A beat that says "no people" must not get the cast description prepended.
            panels.append({"text": text, "character": "no people" not in text})
        sid = f"{key}_{skey}_b{bi}"
        story = {"id": sid, "title": f"{name} / {skey}", "style": STYLES[i % len(STYLES)],
                 "character": ch, "panels": panels}
        with open(os.path.join(OUT, f"{sid}.json"), "w") as f:
            json.dump(story, f, indent=1, ensure_ascii=False)
        made.append(sid)
    print(f"{len(made)} stories -> {OUT}")


if __name__ == "__main__":
    main()
