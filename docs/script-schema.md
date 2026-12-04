# The script file

What you hand `letter_page.py` alongside the art. One JSON file, no other inputs.

```bash
python3 scripts/letter_page.py page.png script.json --out lettered/
```

Everything else is derived from the page itself: panels, figures, faces, where each balloon fits,
how big it has to be for its words, which way its tail points.

---

## Minimum

```json
{
  "lines": [
    {"speaker": "MARA", "text": "You said the roof was safe."},
    {"speaker": "TEO",  "text": "I said it was safe enough."}
  ]
}
```

That works. Everything below is optional and earns its place only when it changes the result.

---

## Full shape

```json
{
  "cast":            { "NAME": "what they look like" },
  "speaker_styles":  { "NAME": "style key" },
  "styles":          { "default": { ... }, "s1": { ... } },
  "lines":           [ { ... }, ... ]
}
```

### `lines` — the only required key

An ordered list. **Order is reading order** — it is imposed on the page, not read back from it,
so the sequence you write is the sequence a reader gets.

| field | type | meaning |
|---|---|---|
| `text` | string | required; the words, already in the language you want on the page |
| `speaker` | string | who says it. Must match a `cast` key when the panel holds more than one figure |
| `caption` | bool | narration. No speaker, no tail, square box pinned to the frame |
| `panel` | int | pin the line to a panel outright, 0-indexed in reading order |
| `at` | `[x, y]` | pin the speaker's face outright, in page pixels |
| `kind` | string | `speech` (default), `shout`, `thought`, `crystal`. `crystal` is a faceted balloon with slightly concave sides, varied per balloon. A text of one to three marks and no letters (`♥`, `!?`, `...`) is sized as an upright reaction balloon in any kind; `♥`, `❤`, `<3` are drawn as a heart shape |

A line is treated as a caption when `caption` is `true`, or when `speaker` is missing, empty, or
one of `NARRATOR` / `CAPTION`. These are equivalent:

```json
{"caption": true, "text": "Thursday. The fourth one this month."}
{"speaker": "NARRATOR", "text": "Thursday. The fourth one this month."}
```

Lines are dealt across panels in reading order, weighted by how many figures each panel holds and
then evened out — a panel with nobody in it rarely carries dialogue, and no panel takes three
balloons while its neighbour takes one. Two lines can land in one panel; the second is kept below
or after the first so the exchange reads in order.

**`panel` and `at` are the manual override for when the automatic reading breaks.** The dealer
guesses a panel from figure counts, and on a strip whose punchline panel holds two figures while
an earlier panel holds one, the guess put the punchline in the wrong place. `"panel": 2` says
outright: this is the third panel in reading order, full stop.

`at` exists because the face detector is trained on realistic art and goes blind on flat,
stylised or painterly panels — on one such strip it found zero faces and the positional fallback
handed a man's yell to the wrong figure standing nearby. `"at": [1454, 770]` names the speaker's
face directly in page pixels; read the coordinates off a grid overlay rather than guessing from
memory, a guess landed on the wrong figure entirely once. A point placed this way is treated as a
face by declaration — it gets the same no-cover guarantee a detected face gets, with a
balloon-sized ring of air around it so the balloon doesn't glue itself to the chin.

### `cast` — descriptions, not names

Used only when a panel holds more than one figure, and then it is the whole job: a detector
found the bodies, and this is what says *which* body. Written for a vision model, so describe
what is visible and distinctive — clothing and hair beat age and mood.

```json
"cast": {
  "MARA": "shaved head, jagged scar through one eyebrow, worn red bomber jacket",
  "BO":   "twelve-year-old, oversized denim jacket covered in enamel pins, yellow rain boots"
}
```

Without a description the speaker falls back to position in reading order, which is right about
as often as you would expect. A description of a prop rather than a person ("holds the map") is
worse than none — the crop it scores is a person, and it will score the wrong one confidently.

Two lines in one panel under different names are treated as two different people even if the
matcher is unsure, so name your speakers consistently.

### `styles` — what the balloons look like

A table of named styles. Produce one from a comic you want to match:

```bash
python3 scripts/measure_style.py refs/ghost_gf.png --out refs/ghost_gf.styles.json
```

then paste its `styles` object in. Every field is optional and falls back to the house default
(white fill, near-black outline, smooth ellipse, kept inside the panel).

| field | type | meaning |
|---|---|---|
| `fill` | `[b,g,r]` | balloon interior |
| `ink` | `[b,g,r]` | outline |
| `text_ink` | `[b,g,r]` | lettering |
| `stroke_frac` | float | outline weight as a fraction of balloon width, e.g. `0.004` |
| `wobble` | float | how far the outline departs from a true ellipse, in units of its radius. `0` is a plotted ellipse; `0.03` is a drawn one; past `0.08` it reads as agitated |
| `brush` | float | ink-line pressure: the outline's weight swells and thins along the contour. `0` is an even line; `0.4` reads as a brush. Varied per balloon, identical on re-render |
| `tail_curve` | float | how far the tail's flanks bow. `0` is a straight wedge, `0.30` hooks |
| `breakout` | bool | may a balloon cross the panel border on this comic |
| `font` | path | lettering face for this style, e.g. `assets/fonts/BalsamiqSans.ttf`. `measure_style.py` fills this in by matching the reference's lettering shape against a catalogue (`scripts/fetch_fonts.py` builds one, Google Fonts, filtered to faces that actually carry Cyrillic if the page needs it) |

Colours are **BGR**, because that is what OpenCV reads and what the measurement writes; copying
a measured table is the intended path, and hand-written colours look inverted if you forget.

Two reserved keys: `default` applies to anything unassigned, and `caption` — if present — applies
to narration boxes.

### `speaker_styles` — who is lettered how

```json
"speaker_styles": {"GHOST": "s1"}
```

A comic can letter two characters differently — a ghost in dark slate beside a human in white —
and `measure_style.py` returns them separately for that reason. Anyone not listed gets `default`.

---

## A complete example

```json
{
  "cast": {
    "ALEX":  "young woman with a dark bob, black turtleneck sweater",
    "GHOST": "pale figure with long white hair, glowing eyes"
  },
  "speaker_styles": {"GHOST": "s1"},
  "styles": {
    "default": {"fill": [255,255,255], "ink": [0,0,0], "text_ink": [0,0,0],
                "stroke_frac": 0.0040, "wobble": 0.029, "tail_curve": 0.30},
    "s1":      {"fill": [102,76,60], "ink": [239,214,190], "text_ink": [239,214,190],
                "stroke_frac": 0.0185, "wobble": 0.029, "tail_curve": 0.30}
  },
  "lines": [
    {"caption": true, "text": "Дві години до світанку."},
    {"speaker": "ALEX",  "text": "Ти знову не спала?"},
    {"speaker": "GHOST", "text": "Я взагалі не сплю."}
  ]
}
```

---

## Command-line options that belong to the page, not the script

| flag | when |
|---|---|
| `--panels N` | the page is panels concatenated with no gutter between them. The panel count is otherwise guessed from the block's aspect, which assumes roughly square panels and gets four portrait frames wrong |
| `--rtl` | manga reading order |
| `--out DIR` | where the layout JSON and the render go |

---

## What comes back

Two files per page. The **layout JSON is the artifact**; the render is for looking at.

```json
[
  {"index": 0, "speaker": "ALEX", "text": "Ти знову не спала?",
   "box": [1030.0, 648.0, 1200.0, 795.0],
   "tail": [1121.0, 341.0],
   "speaker_box": [133.0, 2230.0, 612.0, 3072.0],
   "panel": 2, "font_px": 27, "lines": ["Ти знову", "не спала?"],
   "kind": "speech", "style": "default"}
]
```

Positions are data, so a line can be rewritten or translated and only the affected balloon needs
recomputing — no regenerating the art.

---

## Things worth knowing before you write one

**Text length decides balloon size, and the page settles on one type size.** The size is whatever
the tightest line can hold; every balloon then uses it and only the wrap varies. One very long
line therefore shrinks the type on the whole page — split it into two lines in two balloons
rather than fighting it.

**Reading order is the sequence in `lines`.** If a joke depends on the punchline landing last,
that is where it goes; nothing reorders it.

**A caption is not a cheap balloon.** It has no tail and cannot point at anyone, so a line that
needs attribution should not be one. Conversely a punchline narrated in a caption usually reads
better as the character saying it.

**Speaker names carry no meaning to the tool** beyond matching `cast` and grouping lines. Use
whatever the writer uses.
