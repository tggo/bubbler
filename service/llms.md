# bubble — comic panel lettering service

> Send a finished comic panel (image without text) plus the dialogue lines; get the same panel back
> with speech balloons drawn in, each tail pointing at the speaker's mouth. Lettering only: this
> service never generates or changes the art.

Base URL (self-hosted default): `http://127.0.0.1:8021`. Start it with
`python3 service/server.py [--host 127.0.0.1] [--port 8021]`.

A human try-it page is at `/` (upload, type lines, click speakers, drag `avoid` boxes). Every request
(input, script, output, layout, code revision) is stored server-side for replay and evaluation, under
`history/` (override with the `BP_HISTORY` environment variable). `/history` lists them with a
thumbs up/down rating and a comment per request; the review is saved as `review.json` next to the request.

## Auth

None. The server does not implement authentication and binds `0.0.0.0` by default. Bind it to
`127.0.0.1` (`--host`) or put it behind your own reverse proxy with whatever access control you need.
`GET /health` lists the available fonts.

## POST /letter

`multipart/form-data` with two fields:

| field | content |
|---|---|
| `image` | the panel, PNG or JPEG, max side 4096 px. One panel, not a whole page. |
| `script` | JSON, see below |

```json
{
  "lines": [
    {"speaker": "MAN",  "text": "Where did you have them last?"},
    {"speaker": "ALEX", "text": "Hmm...", "kind": "thought"},
    {"speaker": "ALEX", "text": "I KNOW!", "kind": "shout", "at": [0.7, 0.2]}
  ],
  "placer": "ack",
  "font": "ComicNeue",
  "size": 40,
  "avoid": [[0.35, 0.05, 0.6, 0.4]]
}
```

- `lines` — in reading order. Required: `text` (non-empty). Empty list = image returned unchanged.
- `text` markup — emphasis inside a line: `**YOU**` bold (heavier than the base lettering), `_YOU_` italic, `{red:YOU}` colour (any CSS name or `#rrggbb`); they nest: `{red:**YOU**}`. Text without markup renders exactly as before; unknown or unclosed markup stays literal (`snake_case` is not italic). Wrapping measures the bold, so it stays inside the balloon. Layout `text` keeps the markup. Example `{"speaker": "ALEX", "text": "I said **NO**, _not_ {red:maybe}!"}`.
- `speaker` — any name; it only groups lines by who says them.
- `kind` — `speech` (default), `shout` (spiky), `whisper` (dashed outline, slightly smaller text), `free` (no balloon: big bold text with a white outline, tilted, no tail — sounds, moans, off-panel shouts; tilt alternates +8°/−8° unless the line sets `tilt`), `thought` (cloud), `caption` (box, no tail).
- `object` — `true` when the speaker is a thing, not a person (a lamp, a phone, a radio): no face is searched for this line, `at` is a point on the thing, the tail aims at it and the balloon may sit right beside it. Without it `at` snaps to the nearest face and the balloon keeps off a face-sized box around the point. Example `{"speaker": "LAMP", "text": "Ще одне бажання!", "at": [0.6, 0.3], "object": true}`.
- `train` — `true`/`false`. A train is one speech set as several hand-drawn blocks joined by short necks, with one tail on the first block: the way a letterer sets a monologue. Unset, a `speech` line longer than 64 characters, or one with a blank line (`\n\n`, a paragraph), becomes a train automatically; `false` keeps it one balloon. The text is split at the speaker's pauses (sentence ends, a short opener like "Hey,", commas or conjunctions in long sentences; a paragraph is always a break). Trains are placed after the other balloons and keep off them. In the layout: `{"kind": "train", "beats": [...], "blocks": [[x0,y0,x1,y1], ...], "box": [...], "tail": [x, y], "font_size_px": n}`. Text too long for one panel is still lettered, but the train carries `"warning"` and the layout a top-level `"warnings": ["line N: too much text for one panel: ... split this speech across panels"]` — check it and move part of the speech to another panel.
- `tilt` — `free` lines only: degrees, −45…45, positive = counter-clockwise. Example `{"speaker": "ALEX", "kind": "free", "text": "Ой", "tilt": -25}`.
- `at` — optional `[x, y]`, fractions of the panel (0..1), a ROUGH point near the speaker's head.
  The tail goes to the mouth of the nearest detected face, so a guess within ~0.2 is fine.
  Without `at`, speakers are matched to detected faces **left to right in the order they first
  speak**. So list the left character's line first, or give `at` when that order is wrong.
- `placer` — `ack` (default, usually best) or `bp` (alternative; try it when `ack` covers
  something important). Which works better depends on the panel.
- `keep_meta` — `false` (default): the returned PNG carries no metadata except the colour profile — no EXIF, no PNG text chunks (ComfyUI's `prompt`/`workflow`), no XMP, comment or DPI. `true`: those are copied from the input (PNG or JPEG) into the output PNG. The ICC colour profile is always kept, either way.
- `font` — a name from `GET /health` → `fonts`. Default `ComicNeue`.
- `avoid` — optional list of shapes, fractions of the panel: things balloons should not cover
  (a prop, a sign, a hand gesture — anything the detectors cannot know about). Each shape is a
  rect `[x0, y0, x1, y1]` or a polygon `[[x, y], [x, y], ...]` (3+ points); mix freely. It is a
  weighted cost, not a ban: a balloon still goes there when nothing else fits. Draw it tight —
  a polygon around the object beats a big rect. Faces are avoided automatically (hard), and so
  are people's bodies (soft; silhouettes from SAM3, or a guess under each face when SAM3 is
  unavailable — `layout.person_mask` is `sam3` or `fallback`). Placer `ack` only.
- `size` — font size in px at 1080 px panel width (scales with the panel). Default 40. Do NOT pre-scale it to your image width — the service does that. Clamped to 16–56; when clamped the layout carries `font_size` (used) and `font_size_asked`. Captions
  use 0.8× of it.

### Response

Default: `image/png` (the lettered panel, same size as the input). The layout is in the
`X-Layout` response header as JSON.

With `?format=json`: `{"image": "<base64 PNG>", "layout": {...}}`.

`layout` holds pixel coordinates of this image: `faces` (detected mouth points),
`speakers` (the point each line's tail aims at, `null` = no tail), `balloons` (per line:
`kind`, `text`, centre `at` or `box`, `tail` end aimed at, `tail_drawn` where the drawn tail really ends — `null` when none was drawn), `placer`, `font`, `ms`.

Check `speakers` when the result looks wrong: a `null` means no face was found for that speaker
(give `at`); a point on the wrong character means the left-to-right guess was wrong (give `at`).

Errors: `400 {"error": "..."}` for bad input.

## Examples

```bash
curl -s http://127.0.0.1:8021/letter \
  -F image=@panel.png \
  --form-string 'script={"lines":[{"speaker":"MAN","text":"Where?"},{"speaker":"ALEX","text":"Hmm..."}]}' \
  -o lettered.png
```

```python
import json, requests
r = requests.post("http://127.0.0.1:8021/letter?format=json",
                  files={"image": open("panel.png", "rb")},
                  data={"script": json.dumps({"lines": [{"speaker": "ALEX", "text": "Okay."}]})})
r.raise_for_status()
out = r.json()   # out["image"] base64 PNG, out["layout"]
```

## Tips

- Letter each panel separately, then assemble the page or strip. Leave sky/wall space near the
  speakers' heads when generating the art; balloons are placed on the calmest area near the speaker.
- Keep lines short (under ~12 words). Long text makes big balloons that cover the art.
- Requests are handled one at a time; a panel takes about 0.2–2 s.
- The source: `bubble_placer/panel.py` (the lettering logic) and `service/server.py` (this wrapper).
