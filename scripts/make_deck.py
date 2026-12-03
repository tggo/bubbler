#!/usr/bin/env python3
"""Assemble the erase / tail / shape findings into one self-contained HTML deck.

    python3 scripts/make_deck.py

Only art we generated ourselves is shown at full fidelity. The real corpora (webtoon, single-artist colour)
stay out of this file entirely — the findings drawn from them are reported as numbers.
"""
from __future__ import annotations

import base64
import glob
import html
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, "variants", "findings.html")

CSS = """
/* Print-shop palette: warm stock, process cyan, ink. Tokens only — components never reach
   inside a media query, so the viewer's theme toggle can override the OS preference. */
:root{
  --stock:#F4EFE5; --stock-2:#EBE4D6; --ink:#16130F; --ink-2:#5B5348;
  --rule:#D8CFBE; --accent:#17708C; --bad:#A33A2E; --good:#3E7A52;
  --serif:ui-serif,Georgia,"Iowan Old Style","Times New Roman",serif;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,"Cascadia Mono",monospace;
}
@media (prefers-color-scheme:dark){
  :root{--stock:#14120F; --stock-2:#1D1A15; --ink:#EDE6D9; --ink-2:#A79C8B;
        --rule:#332E26; --accent:#5FB4CE; --bad:#E08376; --good:#7FC095;}
}
:root[data-theme="dark"]{--stock:#14120F; --stock-2:#1D1A15; --ink:#EDE6D9; --ink-2:#A79C8B;
        --rule:#332E26; --accent:#5FB4CE; --bad:#E08376; --good:#7FC095;}
:root[data-theme="light"]{--stock:#F4EFE5; --stock-2:#EBE4D6; --ink:#16130F; --ink-2:#5B5348;
        --rule:#D8CFBE; --accent:#17708C; --bad:#A33A2E; --good:#3E7A52;}

*{box-sizing:border-box}
body{margin:0;background:var(--stock);color:var(--ink);font:16px/1.65 var(--sans);
     -webkit-font-smoothing:antialiased}
.wrap{max-width:1140px;margin:0 auto;padding:56px 24px 120px;
      display:flex;flex-direction:column;gap:0}
.masthead{border-bottom:2px solid var(--ink);padding-bottom:22px;margin-bottom:38px}
h1{font:600 clamp(30px,4.4vw,46px)/1.08 var(--serif);margin:0 0 12px;letter-spacing:-.015em;
   text-wrap:balance}
.standfirst{max-width:64ch;color:var(--ink-2);font-size:17px;margin:0}
section{padding:36px 0;border-top:1px solid var(--rule);
        display:flex;flex-direction:column;gap:14px}
section:first-of-type{border-top:none;padding-top:0}
.eyebrow{font:600 11px/1 var(--mono);letter-spacing:.14em;text-transform:uppercase;
         color:var(--accent);margin:0}
h2{font:600 clamp(21px,2.6vw,27px)/1.2 var(--serif);margin:0;text-wrap:balance}
h3{font:600 17px/1.3 var(--serif);margin:10px 0 0}
p{margin:0;max-width:66ch}
.dim{color:var(--ink-2)}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14.5px}
th,td{padding:10px 12px;text-align:right;border-bottom:1px solid var(--rule)}
th:first-child,td:first-child{text-align:left}
thead th{font:600 11px/1.3 var(--mono);letter-spacing:.1em;text-transform:uppercase;
         color:var(--ink-2);border-bottom:1.5px solid var(--ink)}
td{font-family:var(--mono)}
td:first-child{font-family:var(--sans)}
td.k{color:var(--accent);font-weight:700}
td.bad{color:var(--bad);font-weight:700}
pre{font:13px/1.7 var(--mono);color:var(--ink-2);background:var(--stock-2);
    border:1px solid var(--rule);border-radius:4px;padding:16px 18px;margin:0;overflow-x:auto}
figure{margin:8px 0 0;display:flex;flex-direction:column;gap:9px}
figure img{width:100%;display:block;border:1px solid var(--rule);border-radius:3px;
           background:var(--stock-2)}
figcaption{color:var(--ink-2);font-size:13.5px;max-width:70ch}
.callout{background:var(--stock-2);border:1px solid var(--rule);border-radius:4px;
         padding:18px 20px;display:flex;flex-direction:column;gap:10px}
.callout b{color:var(--ink)}
/* The device that carries this report: a figure that was claimed, struck, and what it was. */
.ledger{display:grid;grid-template-columns:auto 1fr;gap:8px 18px;align-items:baseline;
        font-family:var(--mono);font-size:14px}
.ledger .claim{text-decoration:line-through;text-decoration-thickness:1.5px;
               color:var(--ink-2)}
.ledger .truth{color:var(--bad);font-weight:700}
.ledger dt{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink-2)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:20px}
a{color:var(--accent)}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""


def b64(path: str, width: int = 1100) -> str:
    im = cv2.imread(path)
    if im is None:
        return ""
    if im.shape[1] > width:
        im = cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])),
                        interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def fig(path: str, cap: str, width: int = 1100) -> str:
    src = b64(path, width)
    if not src:
        return ""
    return (f'<figure><img src="{src}" alt=""><figcaption>{cap}</figcaption></figure>')


def with_balloons(limit: int = 6) -> list[str]:
    """Panels that actually contain balloons, most first.

    Sorting the directory by name picked the `caption_*` generations, which came out with no
    balloon at all — so the figure captioned "generated with balloons" showed none, and the shape
    overlay had nothing to highlight. Rank by what the detector finds instead of trusting the
    prompt that asked for it.
    """
    from bubble_placer.bubbleseg import balloon_instances
    scored = []
    for f in sorted(glob.glob("bubbles/*.png")):
        img = cv2.imread(f)
        if img is None:
            continue
        scored.append((len(balloon_instances(img, conf=0.3)), f))
    scored.sort(key=lambda r: -r[0])
    return [f for n, f in scored if n > 0][:limit]


def shape_overlay(limit: int = 3) -> str:
    """Render body/tail/class overlays fresh, so the deck shows the current code's behaviour."""
    from bubble_placer.bubbleseg import balloon_instances
    from bubble_placer.shape import analyse
    tiles = []
    for f in with_balloons(limit):
        img = cv2.imread(f)
        if img is None:
            continue
        ov = img.copy()
        for m in balloon_instances(img, conf=0.3):
            b = analyse(m, img=img)
            if b is None:
                continue
            ov[b.body > 0] = (0.55 * ov[b.body > 0] + 0.45 * np.array([90, 220, 90])).astype(np.uint8)
            cv2.putText(ov, b.kind, (int(b.box[0]), max(16, int(b.box[1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        s = 780 / ov.shape[1]
        tiles.append(cv2.resize(ov, (780, int(ov.shape[0] * s))))
    if not tiles:
        return ""
    h = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.full((h - t.shape[0], t.shape[1], 3), 24, np.uint8)]) for t in tiles]
    p = "/tmp/_deck_shapes.jpg"
    cv2.imwrite(p, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return p


def main():
    et = sorted(glob.glob("variants/erase_truth/*__lama.jpg"))
    strips = sorted(glob.glob("comics/*_s1*.png"))
    shapes = shape_overlay()

    fig_erase = fig(et[1] if len(et) > 1 else (et[0] if et else ""),
                    "Original, lettered, restored. The face under the balloon is gone by "
                    "construction. Note the white spike still standing on the right \u2014 the "
                    "tail survived the erase.") if et else ""
    fig_shape = fig(shapes,
                    "Every balloon here is labelled `round`, including the two spiky shout "
                    "balloons at the lower left. The green overlay is the mask the classifier "
                    "sees \u2014 smooth in all cases.") if shapes else ""
    bubs = with_balloons(1)
    fig_clean = fig(strips[3] if len(strips) > 3 else "",
                    "Never lettered, so the erase can be scored against a real original.", 900)
    fig_bub = fig(bubs[0] if bubs else "",
                  "Generated with balloons \u2014 five on this page. Shapes are clean, the text "
                  "is gibberish, and the tails are drawn as detached strokes rather than as "
                  "filled continuations of the balloon.", 900)

    doc = f"""<title>bubble-placer \u2014 what the erase actually does</title><style>{CSS}</style>
<div class="wrap">

<header class="masthead">
  <h1>What the erase actually does</h1>
  <p class="standfirst">Three findings about removing speech balloons from comic pages. Two of
  them are corrections: a measurement that read as a success and was not. Every image here we
  generated ourselves &mdash; the scraped corpora appear only as numbers.</p>
</header>

<section>
  <p class="eyebrow">The measurement</p>
  <h2>A truth that published comics cannot give</h2>
  <p>Every number we had about the erase was indirect. The leak probe asks whether the erasure is
  <i>detectable</i>, which is a proxy and the ceiling of what a published page allows: the art
  under a balloon does not exist. The balloon was always there.</p>
  <p>Generated art supplies the missing term &mdash; the page <i>before</i> the balloon.</p>
  <pre>clean generated panel          the truth
  + composite a balloon at a known position
lettered panel                 stands in for a real comic
  &#8594; the real pipeline: segment &#8594; mask &#8594; inpaint
restored panel                 compare against the truth</pre>

  <h3>Reconstruction inside the balloon area</h3>
  <div class="scroll"><table>
  <thead><tr><th>inpainter</th><th>MAE</th><th>PSNR dB</th><th>leak AUC</th></tr></thead>
  <tbody>
  <tr><td>cv2 Telea</td><td>58.33</td><td>10.07</td><td class="bad">0.938</td></tr>
  <tr><td>LaMa</td><td class="k">52.31</td><td class="k">10.20</td><td class="k">0.706</td></tr>
  </tbody></table></div>

  <div class="callout">
    <p><b>The last two columns disagree, and both are right.</b> By detectability LaMa beats cv2
    by a wide margin. By fidelity to the truth it barely wins at all. LaMa produces fills that
    blend in without being correct &mdash; which is what this pipeline needs, but it is now a
    measurement rather than an assumption.</p>
    <p>PSNR near 10 dB is not an indictment of the inpainter. A balloon over a face destroys that
    face; nothing recovers it. The number says how much was lost, not how well it was guessed.</p>
  </div>
  {fig_erase}
</section>

<section>
  <p class="eyebrow">The defect it exposed</p>
  <h2>The tail survives the erase</h2>
  <p>Splitting mask recall by part turns a healthy average into a defect:</p>
  <div class="scroll"><table>
  <thead><tr><th>part of the balloon</th><th>recall</th><th>missed entirely</th></tr></thead>
  <tbody>
  <tr><td>body</td><td class="k">0.994</td><td>0 / 40</td></tr>
  <tr><td>tail</td><td class="bad">0.026</td><td class="bad">39 / 40</td></tr>
  </tbody></table></div>
  <div class="callout">
    <p><b>Why this matters more than its area.</b> The tail is the part of a balloon that says
    <i>who is speaking</i>. A tail left behind does not merely hint that lettering was here &mdash;
    it names the speaker. The pipeline patches tails in from a detector that covers 34&ndash;81% of
    samples depending on corpus; everywhere else the tail stays in the &ldquo;clean&rdquo; art, and
    nothing we measured was looking at it.</p>
  </div>
</section>

<section>
  <p class="eyebrow">Two corrections</p>
  <h2>Recovering a tail, twice wrongly</h2>
  <div class="callout">
    <p><b>Split it out of the mask.</b> A balloon is a fat blob with a thin spike, so an opening
    sized to the body should delete the spike and keep the blob.</p>
    <dl class="ledger">
      <dt>reported</dt><dd class="claim">100% of tails recovered</dd>
      <dt>actually</dt><dd class="truth">the mask holds no tail to separate &mdash; the opening was
      shaving boundary pixels, and every &ldquo;tip&rdquo; sat on the balloon rim</dd>
    </dl>
  </div>
  <div class="callout">
    <p><b>Flood-fill it out of the image.</b> The tail is the same fill as the interior, enclosed
    by the same stroke, so a fill seeded inside the balloon should run down it.</p>
    <dl class="ledger">
      <dt>reported</dt><dd class="claim">97% on the generated corpus</dd>
      <dt>actually</dt><dd class="truth">that model draws tails as detached dark arrows, or omits
      them &mdash; there was nothing to fill</dd>
    </dl>
  </div>
  <p>Both numbers looked excellent; both were caught by looking at the picture. The method was
  then validated against detected tails on real pages &mdash; and the first validation was itself
  incomplete, because it counted only how often a recovered tail agreed with a detected one:</p>
  <div class="scroll"><table>
  <thead><tr><th>corpus</th><th>balloons with a tail</th><th>recall</th><th>fires where there is no tail</th></tr></thead>
  <tbody>
  <tr><td>single-artist colour</td><td>68%</td><td>1.00</td><td class="bad">1.00</td></tr>
  <tr><td>webtoon &mdash; colour</td><td>34%</td><td>0.51</td><td class="bad">0.47</td></tr>
  </tbody></table></div>
  <div class="callout">
    <dl class="ledger">
      <dt>reported</dt><dd class="claim">90% agreement on colour art</dd>
      <dt>actually</dt><dd class="truth">the method emits a tail for every balloon, including
      every balloon that has none &mdash; agreement was tracking how often tails happen to exist,
      not whether the method can find them</dd>
    </dl>
    <p>A recall figure without its false-positive counterpart says nothing. Measured properly,
    this approach has no discriminative power at all: it cannot tell a balloon with a tail from
    one without. Tails have to come from a detector trained to find them, not from morphology.</p>
  </div>
</section>

<section>
  <p class="eyebrow">The same defect again</p>
  <h2>The mask carries the body and nothing else</h2>
  <p>Shape ought to change placement: a caption box has no tail and belongs in a corner, a
  thought balloon trails circles instead of a spike, a shout balloon is jagged by design. So the
  next step looked like classifying balloons by shape from the mask &mdash; solidity, rectangular
  fill, outline roughness.</p>
  <div class="callout">
    <dl class="ledger">
      <dt>expected</dt><dd class="claim">five shape classes, read off the outline</dd>
      <dt>measured</dt><dd class="truth">77 of 79 balloons classified <code>round</code>; peak
      outline roughness 1.63 against a threshold of 1.9, so <code>jagged</code> never fires at
      all</dd>
    </dl>
    <p>The segmentation returns a smoothed blob. A spiky shout balloon and a soft oval come back
    as the same mask, so nothing downstream can tell them apart. This is the third instance of
    one fact: <b>the mask holds the balloon body accurately and carries nothing else</b> &mdash;
    not the tail, not the character of the outline.</p>
  </div>
  {fig_shape}
  <p>Both remaining questions therefore point at the image rather than the mask. That worked for
  tails on colour art and failed on white paper; there is no reason to assume outlines will
  behave differently, so it needs measuring, not assuming.</p>
</section>

<section>
  <p class="eyebrow">The material</p>
  <h2>Two generated corpora, two jobs</h2>
  <p>Clean four-panel stories with no lettering at all &mdash; zero leak by construction, which is
  what made the first measurement possible. And panels generated <i>with</i> balloons, to study
  shape.</p>
  <div class="grid2">
  {fig_clean}
  {fig_bub}
  </div>
</section>

</div>"""
    with open(OUT, "w") as f:
        f.write(doc)
    print(f"-> {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
