"""Split one long speech into the beats of a balloon train.

A letterer breaks a monologue where the voice pauses, not where a line runs out of room. Taken
off the reference train (one speech, four blocks):

    "Hi, I admit that while trying on my collars to make the drawigs, I played around a bit.
     Putting them on turns me on instantly!!!"
    -> "Hi," | "I admit that ... drawigs," | "I played around a bit." | "Putting ... instantly!!!"

Read as rules, in order:
1. Every sentence end is a break.
2. A one- or two-word opener closed by a comma ("Hi,", "Well, look,") stands alone — it is the
   breath before the speech.
3. A sentence too long for one block breaks at its punctuation (comma, semicolon, dash), at the
   mark that leaves the halves most even; failing that, before a conjunction; failing that, at
   the middle word.
4. Fragments too short to stand ("Okay?") join a neighbour, if the result still fits; two
   short sentences side by side ("The pasta was fine. The sauce was fine.") share one block.
   A cut never leaves a conjunction at the end of a block, nor a scrap under 20 characters
   when another cut exists.
5. A blank line (paragraph) is always a break and nothing merges across it.

`max_chars` is the block budget: the reference's longest beat is 61 characters (four lines of
about 15).
"""
from __future__ import annotations

import re

_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+")
_SOFT = re.compile(r"(?<=[,;:—–])\s+|\s+(?=[—–]\s)")
# Words a clause starts with. Not "after"/"before"/"since": as often prepositions as not, and
# cutting before one split "wearing it long | after I finished" mid-phrase.
_CONJ = {"and", "but", "so", "because", "when", "while", "if", "though", "although", "then",
         "or", "which", "who", "until", "whether", "unless", "whereas"}


SHORT_SENT = 24     # two sentences this short read as one breath ("The pasta was fine. The
                    # sauce was fine.") — set below the reference's "I played around a bit." +
                    # 40-char follow-up, which its letterer kept apart
MIN_PIECE = 20      # a cut may not leave a scrap shorter than this ("The answer,") if any other
                    # cut exists


def _last_word(s: str) -> str:
    w = s.split()
    return w[-1].lower().strip(",.;:—–") if w else ""


def _halves(s: str, max_chars: int) -> list[str]:
    if len(s) <= max_chars:
        return [s]
    mid = len(s) / 2

    def ok(c: int) -> bool:
        # A beat never ends on a conjunction: cutting before "then" in "unfolded it, and then
        # sat down" left "and" hanging at the end of a block.
        return bool(s[:c].strip()) and bool(s[c:].strip()) and _last_word(s[:c]) not in _CONJ

    def roomy(cs: list[int]) -> list[int]:
        good = [c for c in cs if len(s[:c].strip()) >= MIN_PIECE and len(s[c:].strip()) >= MIN_PIECE]
        return good or cs

    cuts = roomy([c for c in (m.end() for m in _SOFT.finditer(s)) if ok(c)])
    if not cuts:
        words = [m.start() for m in re.finditer(r"\s+", s)]
        cuts = roomy([w for w in words if ok(w)
                      and s[w:].split()[0].lower().strip(",.") in _CONJ])
        if not cuts:
            # Cutting a clause at its middle word breaks a phrase ("long | after"). A block a
            # third over budget reads better than that, so only a far-too-long run is halved.
            if len(s) <= 1.3 * max_chars:
                return [s]
            cuts = [w for w in words if ok(w)]
    if not cuts:
        return [s]
    c = min(cuts, key=lambda k: abs(k - mid))
    return _halves(s[:c].strip(), max_chars) + _halves(s[c:].strip(), max_chars)


def _para(text: str, max_chars: int, min_chars: int, first: bool) -> list[str]:
    text = " ".join(text.split())
    sents = [x.strip() for x in _END.split(text) if x.strip()]
    beats: list[str] = []
    if first and sents:
        # The opener ("Hi,", "Well, look,") is the breath before the whole speech — only at the
        # start of it. Applied per paragraph it took "The answer," off a later one.
        m = re.match(r"^((?:\S+\s+)?\S+,)\s+(.{%d,})$" % min_chars, sents[0])
        if m and len(m.group(1).split()) <= 2:
            beats.append(m.group(1))
            sents[0] = m.group(2)
    # Short sentences side by side share a block.
    packed: list[str] = []
    for x in sents:
        if packed and len(x) <= SHORT_SENT and len(packed[-1]) <= SHORT_SENT \
                and len(packed[-1]) + 1 + len(x) <= max_chars:
            packed[-1] += " " + x
        else:
            packed.append(x)
    opener = len(beats)
    for x in packed:
        beats.extend(_halves(x, max_chars))
    # A scrap too short to stand joins a neighbour: the one before if there is one (the opener
    # excepted), else the one after.
    out: list[str] = []
    for b in beats:
        if len(out) > opener and len(b) < min_chars and len(out[-1]) + 1 + len(b) <= max_chars:
            out[-1] += " " + b
        else:
            out.append(b)
    if len(out) > opener + 1 and len(out[opener]) < min_chars \
            and len(out[opener]) + 1 + len(out[opener + 1]) <= max_chars:
        out[opener:opener + 2] = [out[opener] + " " + out[opener + 1]]
    return out


def split_beats(text: str, max_chars: int = 64, min_chars: int = 12) -> list[str]:
    """Beats for a whole speech. A blank line is a paragraph: always a break, never merged
    across — the writer marked a pause there, which outranks anything read off punctuation."""
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [b for i, p in enumerate(paras) for b in _para(p, max_chars, min_chars, i == 0)]
