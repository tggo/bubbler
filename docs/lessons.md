# Lessons learned

These are the working notes from building bubble-placer: where a speech balloon goes on a comic page, and how to letter one from a script. They are kept because most of what follows was learned by reporting a number, believing it, and being wrong. Those mistakes are cheap to repeat and expensive to spot. Read this before touching the measurement code.

## What the tool does

`scripts/letter_page.py page.png script.json` takes unlettered art plus a script and produces a layout. Balloon size comes from the words, the speaker is resolved by name against detected figures, reading order is imposed, and the tail is drawn from measured geometry. The JSON is the artifact. The render is a separate step, so a line can be rewritten without recomputing the page.

Everything else in the repo exists to check that the placement is any good.

## The rules that cost the most to learn

**Measure the reference before trusting a metric.** The headline metric said a professional letterer scored 0.687 while a rule that avoids everything scored 0.940. The metric was anti-correlated with the craft. Real letterers cover characters 23% and faces 12% of a balloon's area, because a balloon belongs near whoever is speaking and pages are crowded. Scoring the ground truth as if it were a placer is the check that catches this, and it is cheap. Do it first, every time a metric is added.

**A recall figure without its false-positive counterpart says nothing.** Tail recovery was reported at "90% agreement on colour art". Measured properly, it fires on 100% of balloons, including 100% of the balloons that have no tail. The agreement was tracking how often tails happen to exist. Any "we found X% of them" needs "and we claimed one Y% of the time there was none" beside it, or it is not a result.

**Validate the instrument before believing its verdict.** Qwen3-VL answered "unclear" to every tail, then returned byte-identical descriptions for visibly different images. Asking it to reply with the literal word BANANA exposed the cause. See the node traps below. A judge that fails silently looks exactly like a subject that is bad.

**Rectangles overstate occupancy.** A character's bounding box also covers the wall behind their shoulder. Charging that as occupied pushed balloons into panel margins and onto figures. Cost must be modulated by local detail, never filled flat across a box. This bug was fixed on the body and immediately reappeared on the head band, which is the top 45% of the same rectangle and spans whatever the figure stands in front of.

**When guessing twice has failed, render the intermediate.** Two rounds of reasoning about why balloons would not move produced nothing. Dumping the cost surface as an image showed the cause in a second. The same held for the tail: the eye said "no tail", the metric said "90 degrees, wrong direction", and both were wrong. An angle of exactly 90.0 with a gap of exactly 0.00 is a degenerate case, not an error.

**The evaluation harness quietly used inputs production does not have.** Balloon size came from the ground-truth box, the speaker from an association that needs the balloon to already exist, and sibling balloons from their true positions. Numbers measured that way describe an easier task than the one being built. `letter.py` derives all three instead; the older placers still do not.

## Corpus and how to read its numbers

`bubble_placer/sources.py` declares each corpus with three fields that decide how a score may be read:

- `diverse`: more than one artist?
- `showable`: may crops appear in a shared report?
- `headline`: counted in the top-line number?

Two corpora are a single artist, so their scores are not generalisation claims, and the report prints that beside them.

Conventions differ enough that a single average describes none of them. Golden-age letterers cover characters 5% of the time; a single-artist colour corpus covers them 49% of the time. Calibrate per corpus.

## Magi (ragavsachdeva/magiv2) specifics that bite

- `texts` are the **text region**, not the balloon. Erasing only the text leaves an empty balloon shell in the art, which is louder than any inpainting artifact.
- `tails` are bounding boxes of the whole tail **shape**. Their centre sits midway along the tail, not at the tip. The tip is the corner furthest from the balloon.
- `sort_texts_within_panel` is **manga-specific** (right to left). On Western pages the order comes out reversed. Measured against it, letterers appeared to violate reading order 83% of the time. Sort reading order yourself, per source.
- Panels butted together with no gutter get **merged**. A four-panel strip returns as two. Split panels far wider than tall back into roughly square parts.
- Windowed inference on tall strips merges duplicates with NMS sorted by area, which destroys text ordering. Association indices must be remapped through the merge map, or a line is silently reassigned to the wrong speaker.
- Character detection works on unlettered art. Text-to-speaker association does not, because it needs the balloon. That gap is what the VLM in `scripts/vlm_match.py` fills.

## The segmentation mask carries the body and nothing else

`huyvux3005/manga109-segmentation-bubble` recovers the balloon body almost perfectly (recall 0.994) and the tail essentially never (0.026, missed entirely in 39 of 40). It also smooths the outline: 77 of 79 balloons classify as `round`, and a spiky shout balloon never registers as jagged. Anything about the tail or the character of the outline has to come from the image or from a detector, not from the mask.

## ComfyUI / Qwen3-VL node traps

`AILab_QwenVL_Advanced`, all three verified the hard way:

- `keep_last_prompt: True` makes the node **reuse the previous prompt** and ignore `custom_prompt`. Set it False explicitly.
- An unchanged `seed` lets ComfyUI serve the **cached** node output. Randomise it per call.
- `max_tokens` has a **minimum of 64**; below it the graph returns a 400. Swallowing that exception is how a matcher silently falls through to a positional fallback and puts tails on the wrong faces.

Report VLM failures at least once. Silent degradation reads as mediocre accuracy, not an outage.

## Remote jobs on a shared GPU host

- Detach with `setsid nohup ... < /dev/null &`. A bare `nohup ... &` over ssh stays in the session ssh created and is swept when the connection ends. That killed a 2813-page run at page 1608, with the log cut mid-line and no error.
- Clear the remote status file before launching, not just the outputs. A stale `"done"` is indistinguishable from this run having finished.
- `pgrep -f name` over ssh **matches the ssh command itself**. A liveness check written that way reported RUNNING for six hours after the job died.
- The GPU is shared with ComfyUI and LoRA training. Free ComfyUI's cache via `/free`, retry page-by-page on OOM, and fall back to CPU rather than aborting the batch.

## Style: measured off a reference page, not assumed

Until this phase every balloon was drawn the same way: white fill, near-black outline, smooth ellipse, kept inside the panel. That is one house style presented as universal. `bubble_placer/style.py` reads the actual properties off a page that is already lettered (fill, ink, outline weight as a fraction of balloon width, wobble, text colour), and `scripts/measure_style.py` turns that into a table a script can carry.

**Cluster, don't average.** A page can letter two characters differently. One reference page letters its ghost in dark slate with pale type and its human in white with black ink. The mean of the two is a grey that belongs to neither. It is the same mistake as one metric averaged across corpora whose conventions differ, which this project had already paid for once (see Corpus, above). Styles come back clustered, and the caller assigns them per speaker via `speaker_styles`.

**Wobble took two wrong measurements before it was right.** First reading: 1.24, a deviation *larger than the balloon's own radius*. The tail was inside the mask, and the ellipse fit counted its spike as radial error. Opening the tail away changed nothing. The second wrong measurement was `cv2.fitEllipse`: it returns its angle for the *first* axis, and sorting the two axes into major/minor breaks that pairing for any balloon wider than it is tall, which is all of them. Paired correctly, it read 0.027-0.032 across four balloons on one page. That is stable, which is the sign something real is being measured. Two rounds of guessing produced nothing; rendering the mask, the body, and the fitted ellipse to an image showed the fault in seconds. Same rule as the cost surface, applied to a fitted curve instead of a heatmap.

## Font: matched the same way, and the obvious test was wrong

`bubble_placer/typeface.py` picks a lettering face by measuring shape, not by guessing from taste. Reference lettering and every catalogue candidate go through **one function** (`profile_binary`), so a font's own metrics are never compared against pixels scraped off ink. The candidate is rendered to pixels first.

**Which features to use was decided by experiment, and intuition was wrong.** 144 renders of 12 faces at 3 sizes and 4 texts: `weight + width` alone scores top-1 0.63 / top-3 0.89. Adding `roundness` (stroke-thickness variation within a glyph, which felt like the strongest signal) *drops* top-1 to 0.56. It tracks which letters happen to appear in a line more than it tracks the face, and on lettering whose text is not chosen by us, that is noise, not signal. The matcher returns a ranked shortlist, not a verdict, because even at its best it is right first only 63% of the time.

**The self-test (ask a face to name itself) failed at first**, and failing it is what caught the real bug. Candidates were rendered at a fixed 96px while the reference was measured at whatever size the lettering happened to be. Stroke thickness read off a distance transform is not scale-free: anti-aliasing makes a thin stroke measure relatively heavier the smaller it is drawn. So Comic Sans compared against itself at a different size did not score zero. Fixed by rendering every candidate at the reference's own cap height.

**Glyph coverage: the "obvious" test (render, look for ink) is the one that lies.** An unmapped codepoint falls back to `.notdef`, and in most display faces `.notdef` is a drawn rectangle, which is ink, plenty of it. That test reported Bangers, Comic Neue, Anton, Baloo 2, Fredoka, Bungee, Archivo Black and Alfa Slab One as Ukrainian-capable. A specimen sheet of the "passing" faces showed eight rows of solid tofu, none of them with a single Cyrillic glyph. Coverage is now read from the font's own `cmap` (`typeface.can_set`), which does not guess. This is the rare case where the indirect measurement beats the direct one; usually it's the other way round.

**A face without the required glyphs draws nothing, silently.** PIL does not raise or draw a placeholder for a missing glyph. It draws empty space. A Ukrainian line in a Latin-only face comes out as a balloon full of gaps, which reads as a *layout* bug, not a font one, and costs an afternoon of looking in the wrong place. Three guards follow:

- `match_font(..., must_set=text)` will not propose a face that can't set the text.
- The renderer checks before drawing and falls back once with a printed warning.
- `fit_text` sizes the balloon with the *same face it will render with*. Sizing with one face and drawing with another puts words outside the balloon, and that failure mode only became reachable once style could pick a face per speaker.

## Tail: one contour with the balloon, not two shapes that touch

The tail used to be drawn as its own polygon with the balloon's ellipse painted over it. That left the balloon's own outline running straight across the tail's mouth, so the tail's white and the balloon's white read as two shapes that happen to touch rather than one draw. `splice_tail` in `bubble_placer/letter.py` drops the arc of the balloon's ring that the tail's mouth covers and grafts the tail's two flanks into the gap, filled and stroked once as a single closed path. The flanks are quadratic curves bowed the same way, so the tip hooks instead of standing as an isosceles wedge (`tail_curve` style property; `0` reproduces the old wedge).

Three geometric bugs on the way, each caught differently:

- **The polygon self-intersected and filled as a bowtie.** The walk has to start just past one lip of the mouth, go the long way round, and arrive at the other lip, where the graft closes it. Any other join order crosses itself.
- **The mouth was far too wide** because its angular width was computed from the ellipse's *smallest* radius, which opens about 31 degrees on a balloon twice as wide as tall. Measured along the outline's own arc length instead, there is no eccentricity to get wrong.
- **After both fixes the tail still read as a sail**, and rather than guess a third time the contour went to an image with its numbers on it. An 88px mouth on a 402px balloon really was the measured 0.22-of-width constant, correctly applied. The constant itself was never one-dimensional. It was measured on a corpus of balloons roughly twice as wide as tall, so it is *also* about 0.44 of height, and on a balloon proportioned 3.4:1 the width-only rule keeps the mouth while the balloon loses its depth. It is held against height too now, and whichever is smaller wins.

**Tails must not cross a sibling balloon.** Two balloons stacked under one speaker had the lower one's tail run straight up through the upper one's last line of text. This was fixed twice because it is two different problems:

- `render()` layers by kind across the whole page: every tail, then every body, then every text. A later balloon's tail can then never sit above earlier lettering. This hides a crossing; it does not prevent one.
- Placement bans the region a placed sibling shades from *this* speaker's head, cast from the head's own position, not the figure's centre. Casting from the centre did nothing, because a standing figure's centre is at the waist and the tail aims at the mouth.

The golden harness checks this as a hard invariant: a tail sampled along its own path must never enter another balloon's box.

## Golden set: `scripts/golden.py`

A dozen hand-verified strips (`tests/golden.json`), each re-lettered and checked against frozen expectations. There are two kinds of check, deliberately kept apart:

- **Invariants fail the run:** order, speaker, tail lands on the declared face, no balloon buries a face, balloon stays in its panel, no tail crosses a sibling, no two balloons overlap or read out of order.
- **Drift is reported and never fails:** box IoU against the frozen run, aspect. A genuinely better placement moves the boxes, and a test that failed on movement would make every improvement look like a regression.

**Validate the harness the same way you'd validate a metric.** We shifted every stored tail by 260px and re-ran the check before trusting a green run meant anything. It produced 4 and 6 failures with exact numbers on the two strips tried. A harness that can't be made to fail on purpose is not proven; it is just quiet.

**The set caught a real outage, not a code regression.** A run went from 11/11 to 14 wrong speakers across five strips with zero local changes. The GPU host's model set had been rebuilt underneath the pipeline (see the next section). The golden set turned a silent accuracy dip into a loud, itemised failure list instead of a vague "the bubbles look a bit worse today."

## The GPU host is not a stable dependency: verify, don't trust the name

Three faults hit the VLM speaker matcher back to back. All were invisible until something actually called the endpoint, and all were fixed by *reading the response body* rather than re-guessing:

- **A pinned model name stopped existing.** A Qwen3-VL-8B checkpoint vanished from the node's own dropdown when the box's model set was rebuilt. Resolve the name against `/object_info` at call time instead of hardcoding it.
- **A node grew a new required input.** `AILab_QwenVL_Advanced` added `quantization`, and every saved workflow predating that returned 400 on validation with `required_input_missing`. A workflow JSON is a snapshot of a schema at save time, and the node keeps moving. Fill any input the schema now requires that the saved graph doesn't have, from the schema's own default, rather than trusting the file.
- **Being listed is not being usable.** One "available" model crashed inside `transformers` building its rotary embedding (a config field genuinely broken on that checkpoint). Another was listed but only partially downloaded, so the node tried to fetch the rest from a gated HF repo and got a 401. Both failures happen *after* the graph passes validation, so a presence check is not enough. The only proof a model works is a reply. `vlm_match.working_model()` probes candidates with a literal one-word prompt and caches the first one that actually answers.

None of this was a bug in this repo. All of it looked exactly like one from the outside. A matcher that silently falls back to guessing speaker-by-position produces plausible-looking, wrong output, not an error message.

## Staged generation: when a single prompt won't hold the mise-en-scene

Some gags depend on one precise staging that text-to-image will not commit to, however the prompt is worded: a boat's gunwale that must occlude a figure, or a shape that has to read as one thing and turn out to be another. Two whole approaches lost to this before a third one worked, and the lesson generalises past this one gag. (The scripts for these experiments are not included in this repository.)

**Prose-reading models negotiate away constraints; tag-reading models obey them.** A prose-prompted model put the camera *above* the boat's rim four rewordings in a row, so nothing could ever be occluded. It always resolved toward "a pleasing illustration of a boat," dropping whichever constraint fought that goal. Switching to an Illustrious-family checkpoint with booru tags fixed camera and pose on the first attempt. `from side`, `on stomach`, `looking away` and `no humans` are not prose the model weighs against its own taste; they are vocabulary it was trained to obey. When a precise camera angle, pose, or exclusion ("no humans") is not landing after several rewordings in one engine, that is a signal to switch languages, not to keep rewording.

**A whole-strip generation re-rolls every panel on one bad panel.** Generating one panel at a time means a bad step costs one step, and each can be looked at before the next is built on it.

**img2img at any single denoise either keeps everything or nothing.** Feeding a reference panel as the starting latent at low denoise (0.45-0.60) kept the *exact* staging, but also the original linework, so the result was a filter over someone else's drawing, not a new one. Past about 0.75 the model discarded the staging along with the style and wandered back to its own idea of "a boat picture." Composition and line could not be separated this way. A blurred or downsampled version of the source loses the staging just as fast as high denoise does, because both routes throw away the same information.

**A painted-block sketch works, but only if it looks painted, not drawn.** A vector-style sketch (flat fills, hard black outlines) gets read as a finished minimalist illustration and left almost untouched. A version with soft gradients, blurred edges and a little noise, at denoise about 0.80, reads as "underpainting to develop", and the model restyles it fully while keeping the blocked-out composition.

**Inpainting beats img2img once the composition is right, because it removes a decision from the model.** Plain img2img kept *relocating* an added figure (into the lake once, to the wrong end of the boat next) because placement was still the model's call. A white-mask region (`SetLatentNoiseMask` in the graph) freezes everything outside it and repaints only inside, so placement becomes the caller's decision, not a suggestion. **Use sharp mask edges, not blurred ones.** An 8px-sigma blur smeared the repaint softly into the frozen boat and read as corroded and warped; a 2px edge kept the graft clean.

**A model that repeatedly fails a request needs a stronger hint than more words.** Two clean denoise-0.95 attempts at "a swimmer's head above water" produced only ripples. The model kept resolving the masked region back to plain water, the path of least resistance for its own prior. Painting a rough colour blob into the masked area first (a dark ellipse for hair, a lighter patch for a cheek turned toward the boat) and inpainting at a lower denoise (about 0.70-0.75) *on top of the hint* worked immediately. The hint pins a starting point the model refines, rather than a possibility it can discard.

**Identity-edit LoRAs repaint content; they do not move the camera.** An identity-edit LoRA held a scene's composition, lighting and style rock solid across edits and added new elements convincingly. But two successive "rotate the boat to full profile" instructions produced nearly identical output. It is trained to edit what's in frame, not to re-stage where the camera sits. Camera and blocking are a generation-time decision, and editing is a content decision. Get blocking right at generation, edit content afterward, not the other way round.

**Crop, inpaint the crop, paste back.** This is cheaper than re-running the whole canvas when only one region needs another pass (for example, refining just the swimmer's head after the rest of the panel is settled). Sizes drift by a couple of pixels through the resize/sampler round-trip, so clamp the paste region to `min(out.shape, mask.shape, canvas.shape)` rather than assuming they match.

## Prior art (GitHub survey, 2026-08-06)

We searched GitHub for anything doing the same job before building further. Nothing found does end-to-end balloon placement with a measured, non-gameable metric the way this repo does. What exists, roughly by distance from this project:

- **[CyberAgentAILab/RALF](https://github.com/CyberAgentAILab/RALF)**: CVPR'24 Oral, retrieval-augmented content-aware layout generation. Closest research neighbour; see below.
- **[PKU-ICST-MIPL/PosterLayout-CVPR2023](https://github.com/PKU-ICST-MIPL/PosterLayout-CVPR2023)**: the actual repo behind the Occ/Rea metric family we already cite from the paper. Worth diffing our `metrics.py` against their reference implementation directly, not just the paper text.
- **[minzhouGithub/CGL-GAN](https://github.com/minzhouGithub/CGL-GAN)**: sibling content-aware ad-layout GAN (Alibaba). Same neighbourhood as PosterLayout and RALF.
- **[liyingxuan1012/Manga109Dialog](https://github.com/liyingxuan1012/Manga109Dialog)** (ICME'24): official line-to-speaker association on Manga109. Same problem our Magi+VLM association path solves; worth checking whether their annotations or method beat what we have.
- **[madeyoga/detect-manga-dialogue](https://github.com/madeyoga/detect-manga-dialogue)**: YOLOv3 on Manga109 for dialogue-box detection. An alternative to `huyvux3005/manga109-segmentation-bubble` worth a comparison run.
- **[manga109/manga109api](https://github.com/manga109/manga109api)** and `manga109tools`: the official annotation-reading toolkit. Check that `ingest.py` isn't hand-parsing what this already solves.
- **[ragavsachdeva/magi](https://github.com/ragavsachdeva/magi)** (464 stars): the code repo behind the `magiv2` checkpoint this project depends on. Last pushed 2025-06-27, over a year quiet as of this survey. Not urgent (the model is stable), but watch for a successor.
- **[johnoneil/MangaTextDetection](https://github.com/johnoneil/MangaTextDetection)**: pre-DL OpenCV text localisation on manga scans. Baseline-of-a-baseline, useful only as a sanity check.
- **[kha-white/manga-ocr](https://github.com/kha-white/manga-ocr)** (2737 stars): the standard Japanese manga OCR. Wrong direction (it reads text, we place it), but the tool to reach for if we ever want to mine *already-lettered* pages as a data source by reading what's in a balloon rather than just where it is.

Full pipelines of the story-to-panels-to-3D-blockout-to-SDXL-to-lettering-to-export kind have no comparable open-source sibling. That space is either scanlation/translation overlays or tiny hobby scripts.

### RALF, closer look

We read the paper's repo (Apache 2.0, arXiv 2311.13602) rather than just the abstract. Two ideas are worth stealing, one metric is worth diffing against, and it isn't runnable on our data as-is.

**Retrieval augmentation is the part worth taking.** RALF doesn't just condition an autoregressive transformer on the target canvas. At both train and inference time it retrieves the *k* nearest training examples (by DreamSim image-embedding similarity, precomputed) and feeds their real layouts in as reference. The model doesn't have to memorise "where things go" purely in its weights; it borrows structure from the closest real examples it's seen. This matters here specifically because our corpus (1995 balloons / 415 pages) is tiny next to PKU/CGL (tens of thousands of posters). A from-scratch learned placer would be data-starved, but a retrieval-augmented one only needs enough data to retrieve *from*, not enough to memorise the whole distribution. If a learned model happens (see the roadmap in the README), this is the architecture shape to start from, not a plain heatmap regressor.

**Their Occlusion metric uses a real saliency model; ours uses a hand-built proxy.** Their `occlusion` is the mean output of a trained saliency detector (isnet/basnet) under the element, which is a model's actual judgement of what matters in the image. Our `occ()` (`metrics.py`) is a manual saliency map: edge energy plus flat-filled character/face boxes at fixed weights (0.8 / 1.0). This is exactly the class of bug the "rectangles overstate occupancy" lesson above is about. A real saliency net would presumably grade the wall behind a character's shoulder as unremarkable automatically, instead of needing that fix applied by hand. It is worth a side-by-side run: swap `occ()` for a saliency model's output and see whether the ranking of placers changes. Their `unreadability` is also narrower than our `rea()`: gradient energy restricted to the *text-only* area minus any underlay, where ours (`art_energy`) is just mean edge energy under the whole box regardless of element type.

**Independent confirmation of the erase-and-restore trick.** Their PKU/CGL preprocessing inpaints out the existing layout elements to build the "empty canvas" input. That is the same "erase the real answer, ask the model to put it back" ground-truth method this project uses, arrived at independently for ad posters rather than comic pages. It is a good sign the method isn't idiosyncratic.

**Not directly runnable here.** It needs the PKU or CGL ad-poster datasets (not comics), Docker or Poetry plus PyTorch 1.13, and a 13GB pretrained-cache download just to reproduce their numbers. It is worth reading the architecture, not standing up the repo. Port the retrieval-augmentation *idea* and maybe the saliency-metric comparison, not the code.

## Prototype (2026-08-06): IS-Net saliency instead of the flat box-fill

This was run, not just proposed. `isnet-general-use` (the DIS repo's checkpoint, via `rembg`, with no custom model code; weights self-download from rembg's GitHub release on first call) was run against 12 real samples across all four corpora, through the actual production `saliency_map()`/`occ()`/`rea()` and the three registered placers, not toy reimplementations. Inference ran on a CPU-only GPU-host setup via onnxruntime at about 0.6s/panel, so no GPU was needed. Scoring was done locally where the corpus and ground truth live. (The script, raw numbers and comparison render are not included in this repository.)

Three variants were scored:

- `old`: production, flat 0.8/1.0 box-fill.
- `hybrid`: the surgical swap. Inside character/face boxes, take IS-Net's real value instead of the constant; the background stays 0.45x edge-energy as now.
- `isnet`: full swap, with IS-Net standing in for the whole map.

**Ground-truth sanity check first, as always.** Mean occ of the real letterer's own placement was 0.2575 for old, **0.1594** for hybrid (lower means the metric now thinks the real placement occludes less, which is what we want, since ground truth should score as clean), and 0.2992 for the full-isnet swap (worse than doing nothing). So the targeted fix helps and the wholesale swap doesn't. This confirms the scoping call: don't replace `occ()` wholesale, patch the specific box-fill bug.

**Placer ranking held under all three.** Heuristic still beats top-center still beats random, with no inversion. (An inversion would have killed this outright, the same failure class as the anti-correlated metric this project already found once.) Margins move around a lot between variants at n=12, which is not evidence of anything at this sample size. It is noise, not signal, until run at scale.

**We looked at the actual masks, not just the means.** This is where it got interesting, with three distinct findings, not one:

1. **The predicted bug, confirmed visually.** On one manga panel, the ground-truth balloon sits in a corner the Magi character box technically covers but the actual drawing does not. Busy screentone action sits elsewhere in the same box. Old: flat-filled, occ 0.80. IS-Net: sees the real pixels, occ 0.00, agrees with the letterer. This is the textbook "rectangles overstate occupancy", fixed the way predicted.
2. **A capability we don't have at all, not a bug fix.** On a panel whose subject is a non-human creature there are zero Magi character boxes (it's outside whatever Magi's person detector covers), so the old saliency is near-blank there and reads as an almost-empty panel (occ 0.0095, "place anywhere"). IS-Net lights up the creature precisely and correctly as the panel's actual subject, and the ground-truth balloon sits right on it (occ 0.99). This isn't the box-fill bug. Our framework structurally cannot see a salient non-human subject today, because character boxes are the only "this matters" signal it has. IS-Net adds a whole axis of coverage, not a patch.
3. **One that looked bad in the mean and wasn't, on inspection.** On a full-frame close-up of a single figure, occ got WORSE under both new variants (0.80 to 0.996). The character IS almost the entire panel, so there is no clean spot regardless of metric. IS-Net is just more emphatic about a fact the flat fill already knew roughly. It is not a counter-example to the idea, just a panel where every honest metric agrees it's hard. It was flagged as "concerning" from the numbers alone before looking, and the render is what downgraded it from a red flag to a shrug. Same lesson as the tail-angle degenerate case above: don't trust a number you haven't looked at.

**Verdict: promising, not proven.** n=12 is a spot check, not a result. The magnitudes here mean nothing at corpus scale, only the *shape* of the three findings does. Before touching `metrics.py` for real:

- (a) Run the hybrid swap across the full 1995-balloon corpus and re-check ground-truth sanity and placer ranking at scale.
- (b) Decide separately whether "non-human salient subject" (finding 2) is worth pursuing as its own signal. It answers a different question than the box-fill bug and probably shouldn't be bundled into the same `occ()` change.

## Erase pipeline

The balloon mask comes from segmentation, with flood-fill only as a fallback. Non-dialogue text gets tight boxes: running the flood fill on a sound effect made it escape and mask a fifth of a page. Tails are patched in from Magi where available. Inpainting runs through `iopaint` in batch mode on the GPU host, which means one model load instead of about 15-20s of setup per page through the ComfyUI node.

Erase quality can only be measured against generated art, because a published page has no "before". Measured that way, reconstruction is poor by PSNR for both backends (the art under a balloon is destroyed, not recoverable). But LaMa is far less *detectable* than cv2, at 0.71 against 0.94 leak AUC. Blending in and being correct are different properties, and this pipeline needs the first.
