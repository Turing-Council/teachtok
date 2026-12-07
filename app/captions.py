"""Word timings (estimated per spoken chunk) and TikTok-style ASS captions."""

import re

ACCENT = "&H3476FC&"  # TC HCAI orange #FC7634 in ASS BGR order
MAX_WORDS, MAX_CHARS = 3, 16


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, limit: int = 350) -> list[str]:
    """Group sentences into TTS requests of at most ~limit characters (never splitting a sentence)."""
    chunks, cur = [], ""
    for s in split_sentences(text):
        if cur and len(cur) + 1 + len(s) > limit:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def word_timings(chunks: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """chunks: (text, start, end) of each audio piece -> (word, start, end).

    shortcut: the TTS returns no timestamps, so words share their chunk's time by length (+ a pause weight
    after punctuation); upgrade to forced alignment (e.g. a transcription call) if drift is noticeable.
    """
    out = []
    for text, start, end in chunks:
        words = text.split()
        weights = [len(w) + 2 + (3 if re.search(r"[,.;:!?]$", w) else 0) for w in words]
        total = sum(weights) or 1
        t = start
        for w, wt in zip(words, weights, strict=False):
            d = (end - start) * wt / total
            out.append((w, t, t + d))
            t += d
    return out


def group_words(words: list[tuple[str, float, float]]) -> list[list[tuple[str, float, float]]]:
    groups, cur = [], []
    for w in words:
        if cur and (len(cur) >= MAX_WORDS or len(" ".join(x[0] for x in cur + [w])) > MAX_CHARS):
            groups.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.!?;:,]$", w[0]):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def ts(t: float) -> str:
    cs = max(0, round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def build_ass(words: list[tuple[str, float, float]], title: str, width: int, height: int) -> str:
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, \
Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, \
MarginR, MarginV, Encoding
Style: Cap,Poppins ExtraBold,{width // 8},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,\
{width // 120},{width // 240},5,40,40,0,1
Style: Title,Poppins Bold,{width // 14},&H00FFFFFF,&H00FFFFFF,&H004F0F03,&H004F0F03,1,0,0,0,100,100,0,0,3,\
{width // 48},0,8,60,60,{height // 7},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    if title:
        lines.append(f"Dialogue: 1,{ts(0)},{ts(2.6)},Title,,0,0,0,,{{\\fad(150,300)}}{esc(title)}")
    for group in group_words(words):
        for i, (_, start, end) in enumerate(group):
            # each word gets its own event: same line, current word in the accent colour
            text = " ".join(
                (f"{{\\c{ACCENT}}}{esc(w)}{{\\c&HFFFFFF&}}" if j == i else esc(w))
                for j, (w, _, _) in enumerate(group)
            )
            pop = "{\\fscx85\\fscy85\\t(0,90,\\fscx100\\fscy100)}" if i == 0 else ""
            nxt = group[i + 1][1] if i + 1 < len(group) else end
            lines.append(f"Dialogue: 0,{ts(start)},{ts(max(nxt, start + 0.05))},Cap,,0,0,0,,{pop}{text}")
    return head + "\n".join(lines) + "\n"
