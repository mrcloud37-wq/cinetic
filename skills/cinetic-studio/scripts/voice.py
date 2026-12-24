"""Time an approved script to a finished recording and set it as captions. Works offline.

The words on screen always come from the script. Word times come from a timing file
(ElevenLabs or Whisper JSON) or, without one, from the pauses in the recording. The
second route is an estimate. Requires NumPy and FFmpeg. Measured lines and the burned
picture also use skia-python and uharfbuzz.
"""

import argparse
import difflib
import html
import json
import math
import re
import subprocess as sp
import tempfile
import unicodedata
from fractions import Fraction
from pathlib import Path

import numpy as np
import rhythm

HOP = 0.01
SENTENCE = re.compile(r"[.!?…。！？]+[\"'”’»)\]]*$")
CLAUSE = re.compile(r"[,;:،，；：]+[\"'”’»)\]]*$")
DIRECTION = re.compile(r"\[[^\[\]]*\]")


def _key(word):
    """Letters and digits only, so case, accents and punctuation never block a match."""
    text = unicodedata.normalize("NFKD", word).casefold()
    return "".join(c for c in text if c.isalnum())


def script_words(text):
    """Split at spaces. Drop bracketed voice directions such as [warmly]. A dash joins its neighbor."""
    words = []
    for item in DIRECTION.sub(" ", text.lstrip("\ufeff")).split():
        if _key(item):
            if words and not _key(words[-1]):
                item = words.pop() + " " + item
            words.append(item)
        elif words:
            words[-1] += " " + item
        else:
            words.append(item)
    if not words or not _key(words[0]):
        raise ValueError("The script has no words.")
    return words


def heard_words(data):
    """Read (word, start, end) in seconds from ElevenLabs or Whisper JSON."""
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object with word or character times.")
    letters = data.get("alignment") or (data if "characters" in data else None)
    try:
        if isinstance(letters, dict):
            chars = letters["characters"]
            starts = letters["character_start_times_seconds"]
            ends = letters["character_end_times_seconds"]
            if not len(chars) == len(starts) == len(ends):
                raise ValueError("Character and time counts differ.")
            text = "".join(chars)
            owner = [i for i, c in enumerate(chars) for _ in c]
            quiet = {i for m in DIRECTION.finditer(text) for i in range(*m.span())}
            clean = "".join(" " if i in quiet else c for i, c in enumerate(text))
            found = [(m[0], starts[owner[m.start()]], ends[owner[m.end() - 1]])
                     for m in re.finditer(r"\S+", clean)]
        else:
            rows = data.get("words") or [
                w for part in data.get("segments", ()) for w in part.get("words", ())
            ]
            found = [(w.get("word", w.get("text", "")), w["start"], w["end"]) for w in rows
                     if w.get("type", "word") == "word"]
        found = [(str(w).strip(), float(a), float(b)) for w, a, b in found if _key(str(w))]
    except (KeyError, TypeError) as ex:
        raise ValueError(f"Incomplete timing data: {ex}. Export times for each word.") from ex
    if not found:
        raise ValueError("No word times found. Export word or character timestamps.")
    last = 0.0
    for w, a, b in found:
        if not (math.isfinite(b) and last - 0.05 <= a <= b):
            raise ValueError(f"Times run backwards at {w!r}.")
        last = a
    return found


def _spread(words, start, stop):
    """Share an interval by letter count. A constant stands in for the word's attack."""
    weight = np.array([len(_key(w)) + 1.5 for w in words])
    edge = start + (stop - start) * np.r_[0, np.cumsum(weight)] / weight.sum()
    return [[float(a), float(b)] for a, b in zip(edge, edge[1:])]


def match(words, heard):
    """Put heard times on the approved words. Returns times and the differences to listen to."""
    a, b = [_key(w) for w in words], [_key(h[0]) for h in heard]
    codes = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    same = sum(i2 - i1 for tag, i1, i2, _, _ in codes if tag == "equal")
    if same < 0.5 * len(words):
        raise ValueError(
            f"Only {same} of {len(words)} words match. Check that the script, take and timing belong together."
        )
    times, notes = [None] * len(words), []
    for tag, i1, i2, j1, j2 in codes:
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                times[i] = [heard[j][1], heard[j][2]]
            continue
        if "".join(a[i1:i2]) != "".join(b[j1:j2]):  # A split compound is not a difference.
            notes.append({
                "at": round(heard[min(j1, len(heard) - 1)][1], 3),
                "script": " ".join(words[i1:i2]),
                "heard": " ".join(h[0] for h in heard[j1:j2]),
            })
        if tag == "replace":
            times[i1:i2] = _spread(words[i1:i2], heard[j1][1], heard[j2 - 1][2])
        elif tag == "delete":
            # The recognizer missed these. Use the silence it left, or share the previous word.
            left = times[i1 - 1][1] if i1 else max(0.0, heard[0][1] - 0.2 * (i2 - i1))
            right = heard[j1][1] if j1 < len(heard) else left
            first = i1
            if i1 and right - left < 0.08 * (i2 - i1):
                first, left, right = i1 - 1, times[i1 - 1][0], max(right, times[i1 - 1][1])
            times[first:i2] = _spread(words[first:i2], left, right)
    return times, notes


def speech(samples, rate=16000, pause=0.14):
    """Intervals of audible speech in seconds. Works best on a dry voice without music.

    Speech stands out from rumble and road noise above 1.2 kHz, so the level is read there.
    The floor follows the background, since a scene can open louder than it ends.
    """
    n = round(rate * HOP)
    x = np.asarray(samples, dtype=float)
    x = np.pad(x, (0, -len(x) % n + n)).copy()
    frames = np.lib.stride_tricks.sliding_window_view(x, 2 * n)[::n] * np.hanning(2 * n)
    freq = np.fft.rfftfreq(2 * n, 1 / rate)
    power = np.abs(np.fft.rfft(frames)) ** 2

    db = 10 * np.log10(power[:, freq >= 1200].sum(1) / n**2 + 1e-12)
    loud = np.percentile(db, 95)
    span = round(1 / HOP)
    local = np.lib.stride_tricks.sliding_window_view(np.pad(db, span, mode="edge"), 2 * span + 1)
    floor = np.percentile(local, 10, axis=1)
    gate = np.maximum(loud - 32, np.minimum(floor + 9, loud - 12))
    edge = np.flatnonzero(np.diff(np.r_[False, db > gate, False]))
    runs = []
    for a, b in edge.reshape(-1, 2) * HOP:
        if runs and a - runs[-1][1] < pause:
            runs[-1][1] = float(b)
        else:
            runs.append([float(a), float(b)])
    return [r for r in runs if r[1] - r[0] >= 0.05]


def tighten(words, times, runs):
    """Move a phrase's first word to the sound. Recognizers often start it early, inside the pause."""
    times = [list(t) for t in times]
    for i, (a, b) in enumerate(times):
        if i and a - times[i - 1][1] < 0.09:
            continue
        # The run under the end of the word is the voice. Anything before the pause is not.
        onset = [r[0] for r in runs if a + 0.02 < r[0] <= b + 0.1 and r[1] > b]
        if not onset:
            continue
        if b - onset[-1] >= 0.08:
            times[i][0] = onset[-1]
        elif i + 1 < len(times) and times[i + 1][1] - onset[-1] > 0.16:
            times[i:i + 2] = _spread(words[i:i + 2], onset[-1], times[i + 1][1])
    return times


def estimate(words, runs):
    """Fit the script to the runs of speech. Punctuation should fall on a pause."""
    runs = [list(r) for r in runs]
    if not runs:
        raise ValueError("No speech found in this recording.")
    while len(runs) > len(words):
        k = min(range(len(runs) - 1), key=lambda i: runs[i + 1][0] - runs[i][1])
        runs[k:k + 2] = [[runs[k][0], runs[k + 1][1]]]
    n = len(words)
    sums = np.r_[0, np.cumsum([len(_key(w)) + 1.5 for w in words])]
    pace = sum(b - a for a, b in runs) / sums[-1]
    stop = np.array([0.0 if SENTENCE.search(w) else 0.12 if CLAUSE.search(w) else 0.45 for w in words])
    inside = np.r_[0, np.cumsum([0.35 if SENTENCE.search(w) else 0.0 for w in words])]
    best, back = np.full(n + 1, np.inf), []
    best[0] = 0
    for a, b in runs:
        want = pace * (sums[None, :] - sums[:, None])  # rows start, columns stop
        cost = np.abs(want - (b - a)) + 0.6 * np.abs(want - (b - a)) / (b - a + 0.3)
        cost[:, 1:] += stop[None, :] + np.maximum(0, inside[None, :-1] - inside[:, None])
        cost[np.tril_indices(n + 1)] = np.inf
        total = best[:, None] + cost
        back.append(np.argmin(total, axis=0))
        best = np.min(total, axis=0)
    cuts = [n]
    for row in reversed(back):
        cuts.append(int(row[cuts[-1]]))
    cuts.reverse()
    return [t for (a, b), i, j in zip(runs, cuts, cuts[1:]) for t in _spread(words[i:j], a, b)]


def align(text, recording, timing=None):
    """Return timed words on the recording's own clock, the source of the times and any differences."""
    words = script_words(text)
    samples = rhythm.decode(recording)
    length = len(samples) / 16000
    if timing is None:
        times, notes, source = estimate(words, speech(samples)), [], "estimated"
    else:
        times, notes = match(words, heard_words(timing))
        source = "measured"
        if times[-1][1] > length + 0.25:
            raise ValueError(f"The timing ends at {times[-1][1]:.2f}s, after the {length:.2f}s recording.")
        times = tighten(words, times, speech(samples))
    rows = [{"text": w, "start": round(a, 4), "end": round(min(b, length), 4)}
            for w, (a, b) in zip(words, times)]
    return {"source": source, "words": rows, "differences": notes}


def cues(words, fps, *, start=0.0, fits=None, longest=42, most=7, tail=0.25):
    """Break timed words into single lines. Frame numbers are on the film's clock, stop exclusive.

    fits(text) can measure the real face. Otherwise a line holds up to `longest` characters.
    """
    if not (fps > 0 and math.isfinite(start) and start >= 0 and most >= 1):
        raise ValueError("Check frame rate, start and words per line.")
    fits = fits or (lambda text: len(text) <= longest)
    n, best, back = len(words), [0.0], [0]
    for j in range(1, n + 1):
        end = words[j - 1]
        gap = words[j]["start"] - end["end"] if j < n else 9
        ending = (0 if j == n or SENTENCE.search(end["text"]) else 0.25 if CLAUSE.search(end["text"])
                  else 0.4 if gap >= 0.16 else 1.3 + (len(_key(end["text"])) <= 2))
        low, pick = math.inf, None
        for i in range(j - 1, max(-1, j - 1 - most), -1):
            part = words[i:j]
            if not fits(" ".join(w["text"] for w in part)):
                if i == j - 1:
                    raise ValueError(f"{part[0]['text']!r} is wider than the line. Use a smaller size.")
                break
            seconds = end["end"] - part[0]["start"]
            cost = best[i] + ending + 0.6 + 0.3 * (len(part) == 1) + 3 * max(0, 0.7 - seconds)
            cost += 2 * max(0, seconds - 4)
            for p, q in zip(part, part[1:]):
                cost += 3 * bool(SENTENCE.search(p["text"])) + 4 * (q["start"] - p["end"] >= 0.6)
            if cost < low:
                low, pick = cost, i
        best.append(low)
        back.append(pick)
    spans, j = [], n
    while j:
        spans.append((back[j], j))
        j = back[j]
    spans.reverse()
    first = []
    for i, _ in spans:
        f = round((start + words[i]["start"]) * fps)
        first.append(max(f, first[-1] + 1) if first else f)
    out = []
    for k, (i, j) in enumerate(spans):
        want = max(math.ceil((start + words[j - 1]["end"] + tail) * fps), first[k] + math.ceil(0.8 * fps))
        limit = first[k + 1] if k + 1 < len(first) else math.inf
        # Close short gaps. An empty flash between two lines reads as a mistake.
        stop = limit if limit - want < 0.3 * fps else want
        out.append({
            "text": " ".join(w["text"] for w in words[i:j]),
            "first": first[k],
            "stop": int(stop),
            "parts": [w["text"] for w in words[i:j]],
            "words": [round((start + w["start"]) * fps) for w in words[i:j]],
        })
    return out


def fast(lines, fps, limit=20):
    """Lines above a reading speed in characters per second. Shorten the copy or slow the read."""
    return [(c["first"], c["text"], round(len(c["text"]) * fps / (c["stop"] - c["first"]), 1))
            for c in lines if len(c["text"]) * fps > limit * (c["stop"] - c["first"])]


def subtitles(lines, fps, kind="srt"):
    """SRT or WebVTT text."""
    mark = {"srt": ",", "vtt": "."}[kind]

    def clock(frame):
        ms = round(frame * 1000 / fps)
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}{mark}{ms % 1000:03}"

    body = "\n".join(
        f"{i}\n{clock(c['first'])} --> {clock(c['stop'])}\n"
        f"{html.escape(c['text'], quote=False) if kind == 'vtt' else c['text']}\n"
        for i, c in enumerate(lines, 1)
    )
    return ("WEBVTT\n\n" if kind == "vtt" else "") + body


def under(music, start, seconds, words, *, offset=0.0, dip=11, lead=0.18, recovery=0.45, hold=0.7):
    """A stereo bed for stage.finish that stays down for each phrase and returns in real rests.

    offset is the film time of the recording's first sample. A rest shorter than hold stays down.
    """
    import stage as st

    if min(seconds, lead, recovery) <= 0 or dip < 0 or not words:
        raise ValueError("Supply timed words, a positive length and a dip in dB.")
    phrases = []
    for w in words:
        a, b = offset + w["start"], offset + w["end"]
        if phrases and a - phrases[-1][1] < hold:
            phrases[-1][1] = max(b, phrases[-1][1])
        else:
            phrases.append([a, b])
    bed = np.array(st._slice(music, start, seconds), dtype="f4", copy=True)
    t = np.arange(len(bed)) / st.RATE
    down = np.zeros(len(bed))
    for a, b in phrases:
        u = np.clip(np.minimum((t - a + lead) / lead, (b + recovery - t) / recovery), 0, 1)
        down = np.maximum(down, u * u * (3 - 2 * u))
    bed *= (10 ** (-dip * down / 20))[:, None]
    return bed


class Captions:
    """Draw single measured lines. Colors are ARGB. accent marks the word being spoken."""

    def __init__(self, font, lines, *, frame=(1920, 1080), size=56, y=0.8, axes=None,
                 color=0xFFFFFFFF, accent=None, shade=0.55):
        import lettering as lt
        import skia as sk

        if not 0 <= shade <= 1:
            raise ValueError("Use a shade from 0 to 1.")
        self.sk, self.lines, self.frame = sk, lines, frame
        self.color, self.accent, self.shade = color, accent, shade
        self.soft = 0.16 * size * min(frame) / 1080
        self.runs, last = [], 0
        for c in lines:
            if not last <= c["first"] < c["stop"]:
                raise ValueError(f"Lines overlap or run backwards at {c['text']!r}.")
            last = c["stop"]
            # caption checks the face, size and width. One baseline then holds for every line.
            run = lt.caption(font, c["text"], frame=frame, size=size, y=y, axes=axes)
            w, h = frame
            px = size * min(frame) / 1080
            run = lt.shape(font, c["text"], axes=lt.check_face(font, axes)).place(
                px, run.left, round(h * y + 0.36 * px))
            if not run.fits((0.09 * w, 0.08 * h, 0.91 * w, 0.92 * h)):
                raise ValueError(f"{c['text']!r} leaves the safe area. Move the line inward.")
            self.runs.append(run)

    def state(self, frame):
        """(line, spoken word) for a frame number, or None. Pixels change only with the state."""
        for k, c in enumerate(self.lines):
            if c["first"] <= frame < c["stop"]:
                spoken = sum(f <= frame for f in c["words"]) - 1
                return k, max(0, spoken) if self.accent is not None else 0
        return None

    @property
    def box(self):
        """Even pixel bounds that hold every line and its shade."""
        pad = 4 * self.soft + 2
        ink = np.array([r.ink for r in self.runs])
        l, t = np.floor((ink[:, :2].min(0) - pad) / 2) * 2
        r, b = np.ceil((ink[:, 2:].max(0) + pad) / 2) * 2
        w, h = self.frame
        return int(max(0, l)), int(max(0, t)), int(min(w, r)), int(min(h, b))

    def draw(self, canvas, frame):
        now = self.state(frame)
        if now is None:
            return
        sk, run = self.sk, self.runs[now[0]]
        if self.shade:
            # A close dark edge carries the letters over a pale picture. The wide one softens it.
            dark = sk.ColorSetARGB(round(255 * self.shade), 0, 0, 0)
            for sigma, width in ((self.soft, 1.5 * self.soft), (0.3 * self.soft, 0.7 * self.soft)):
                canvas.drawPath(run.path, sk.Paint(
                    AntiAlias=True, Color=dark, Style=sk.Paint.kStrokeAndFill_Style,
                    StrokeWidth=width, StrokeJoin=sk.Paint.kRound_Join,
                    MaskFilter=sk.MaskFilter.MakeBlur(sk.kNormal_BlurStyle, sigma)))
        canvas.drawPath(run.path, sk.Paint(AntiAlias=True, Color=self.color))
        if self.accent is not None:
            # Color the shaped outlines in place. Nothing in the line moves.
            line = self.lines[now[0]]
            a = sum(len(w) + 1 for w in line["parts"][:now[1]])
            b = a + len(line["parts"][now[1]])
            paint = sk.Paint(AntiAlias=True, Color=self.accent)
            for c in run.clusters:
                if a <= c.start < b:
                    canvas.drawPath(c.path, paint)


def _probe(movie):
    raw = json.loads(sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
        "stream=width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_read_packets,color_space,color_primaries,color_transfer:"
        "stream_side_data=rotation", "-of", "json", str(Path(movie).resolve())]))
    if not raw.get("streams"):
        raise ValueError("The file has no picture track.")
    v = raw["streams"][0]
    rate, mean = Fraction(v["r_frame_rate"]), Fraction(v["avg_frame_rate"])
    if not math.isclose(rate, mean, rel_tol=1e-3):
        raise ValueError("The frame rate varies. Conform the clip with ffmpeg -fps_mode cfr first.")
    # Keep the source's own matrix and tags. Generated clips often carry Rec.601.
    known = "bt709", "smpte170m", "bt470bg", "bt470m", "iec61966-2-1", "unknown"
    color = [v.get(k, "unknown") for k in ("color_space", "color_primaries", "color_transfer")]
    if v["pix_fmt"] not in ("yuv420p", "yuvj420p") or not set(color) <= set(known):
        raise ValueError("Use an 8-bit 4:2:0 Rec.709 or Rec.601 picture. Convert HDR or other formats first.")
    if color[0] == "unknown":
        color = ["bt709"] * 3
    size = v["width"], v["height"]
    if any(int(s.get("rotation", 0)) % 180 for s in v.get("side_data_list", ())):
        size = size[::-1]
    return size, rate, int(v["nb_read_packets"]), color


def burn(movie, output, font, lines, fps, **style):
    """Set the lines over a finished movie. The picture is encoded again, the sound is copied."""
    import skia as sk

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    size, rate, count, color = _probe(movie)
    if not math.isclose(float(rate), fps, rel_tol=1e-4):
        raise ValueError(f"The movie runs at {float(rate):g} fps. The captions were timed at {fps:g}.")
    if not lines or lines[-1]["first"] >= count:
        raise ValueError("The last line starts after the movie ends.")
    art = Captions(font, lines, frame=size, **style)
    l, t, r, b = art.box
    w, h = r - l, b - t
    info = sk.ImageInfo.Make(w, h, sk.kRGBA_8888_ColorType, sk.kUnpremul_AlphaType)
    output.parent.mkdir(parents=True, exist_ok=True)
    tags = [x for k, c in zip(("colorspace", "color_primaries", "color_trc"), color) if c != "unknown"
            for x in ("-" + k, c)]
    matrix = "bt709" if color[0] == "bt709" else "bt601"
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "captioned.mp4"
        p = sp.Popen([
            "ffmpeg", "-hide_banner", "-v", "error", "-i", str(Path(movie).resolve()),
            "-f", "rawvideo", "-pix_fmt", "rgba", "-video_size", f"{w}x{h}", "-framerate", str(rate),
            "-i", "pipe:0", "-filter_complex",
            f"[0:v]scale=out_range=tv,format=yuv420p,setpts=PTS-STARTPTS[a];"
            f"[1:v]scale=out_color_matrix={matrix}:out_range=tv,format=yuva420p[b];"
            f"[a][b]overlay={l}:{t}:format=yuv420:eof_action=pass[v]",
            "-map", "[v]", "-map", "0:a?", "-c:a", "copy", "-r", str(rate), "-c:v", "libx264",
            "-threads", "4", "-preset", "medium", "-crf", "15", "-color_range", "tv", *tags,
            "-movflags", "+faststart", str(pending)], stdin=sp.PIPE)
        was, data = 0, b""
        try:
            for i in range(count):
                now = art.state(i)
                if now != was:
                    surface = sk.Surface.MakeRasterN32Premul(w, h)
                    with surface as canvas:
                        canvas.clear(0)
                        canvas.translate(-l, -t)
                        art.draw(canvas, i)
                    pixels = np.zeros((h, w, 4), np.uint8)
                    surface.makeImageSnapshot().readPixels(info, pixels, w * 4, 0, 0)
                    was, data = now, pixels.tobytes()
                p.stdin.write(data)
        except BrokenPipeError:
            pass  # The status below carries FFmpeg's own reason.
        finally:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            status = p.wait()
        if status:
            raise RuntimeError("FFmpeg could not set the captions.")
        if _probe(pending)[2] != count:
            raise RuntimeError("The captioned movie has a different number of frames.")
        if output.exists():
            raise FileExistsError(output)
        pending.rename(output)


def _frame(text):
    m = re.fullmatch(r"(\d+)x(\d+)", text)
    if not m or not int(m[1]) or not int(m[2]):
        raise argparse.ArgumentTypeError("Write the frame as 1080x1920.")
    return int(m[1]), int(m[2])


def _color(text):
    if not re.fullmatch(r"#?[0-9a-fA-F]{6}", text):
        raise argparse.ArgumentTypeError("Write a color as FFD400.")
    return 0xFF000000 | int(text.lstrip("#"), 16)


def _time(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    timing = json.loads(args.timing.read_text("utf-8-sig")) if args.timing else None
    report = align(args.script.read_text("utf-8-sig"), args.recording, timing)
    fps, (w, h) = float(args.fps), args.frame
    fits = None
    if args.font:
        import lettering as lt

        axes = lt.check_face(args.font)

        def fits(text):
            l, _, r, _ = lt.shape(args.font, text, axes=axes).place(args.size * min(w, h) / 1080, 0, 0).ink
            return r - l <= 0.8 * w
    lines = cues(report["words"], fps, start=args.start, fits=fits, most=args.words,
                 longest=42 if w > h else 26)
    args.out.mkdir(parents=True)
    data = {"fps": str(args.fps), "start": args.start, "frame": [w, h], "size": args.size,
            **report, "lines": lines}
    for name, text in (("captions.json", json.dumps(data, ensure_ascii=False, indent=2) + "\n"),
                       ("captions.srt", subtitles(lines, fps)),
                       ("captions.vtt", subtitles(lines, fps, "vtt"))):
        (args.out / name).write_text(text, "utf-8", newline="\n")
    print(f"{len(report['words'])} words in {len(lines)} lines, {report['source']} times. {args.out}")
    if timing is None:
        print("Estimated from pauses. Check every line against the voice before delivery.")
    for d in report["differences"]:
        print(f"Listen at {d['at']:.2f}s: script {d['script']!r}, heard {d['heard']!r}")
    for f, text, speed in fast(lines, fps):
        print(f"Fast at frame {f}: {speed} characters per second, {text!r}")


def _burn(args):
    data = json.loads(args.captions.read_text("utf-8-sig"))
    burn(args.movie, args.out, args.font, data["lines"], float(Fraction(data["fps"])),
         size=args.size or data["size"], y=args.y, color=args.color, accent=args.accent)
    print(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("time", help="Write captions.json, SRT and WebVTT to a new folder")
    p.add_argument("script", type=Path, help="Approved copy as UTF-8 text, words separated by spaces")
    p.add_argument("recording", type=Path, help="The finished voice take, without music")
    p.add_argument("--timing", type=Path, help="ElevenLabs or Whisper JSON for the same take")
    p.add_argument("--start", type=float, default=0, help="Film time of the take's first sample")
    p.add_argument("--fps", type=Fraction, default=Fraction(60), help="For example 30 or 30000/1001")
    p.add_argument("--frame", type=_frame, default=(1920, 1080), help="For example 1080x1920")
    p.add_argument("--font", type=Path, help="Measure lines with the face you will use")
    p.add_argument("--size", type=float, default=56, help="Relative to a 1080 px short edge")
    p.add_argument("--words", type=int, default=7, help="Most words in a line")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_time)
    p = sub.add_parser("burn", help="Set the captions over a finished movie")
    p.add_argument("movie", type=Path)
    p.add_argument("captions", type=Path, help="captions.json")
    p.add_argument("--font", type=Path, required=True)
    p.add_argument("--size", type=float)
    p.add_argument("--y", type=float, default=0.8, help="Vertical center as a fraction of the frame")
    p.add_argument("--color", type=_color, default=0xFFFFFFFF)
    p.add_argument("--accent", type=_color, help="Color of the word being spoken")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_burn)
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError, RuntimeError, sp.CalledProcessError) as ex:
        parser.exit(1, f"{ex}\n")


if __name__ == "__main__":
    main()
