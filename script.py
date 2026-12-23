"""Script markup -> a list of spoken lines and silences. No torch or ComfyUI imports.

Tags use {braces} because Graydient's render CLI strips <...> and [...] from prompts.
"""
import re

PRESETS = ("normal", "thinking", "happy", "excited", "serious", "shout")
VOICE_NAMES = {"female": "caramel-2-female", "male": "caramel-2-male",
               "caramel-2-female": "caramel-2-female", "caramel-2-male": "caramel-2-male"}
HINTS = {"short": "<p:200>", "beat": "<p:500>", "long": "<p:900>"}
TAG = re.compile(r"\{([^{}]*)\}")
PAUSE = re.compile(r"pause\s*[:= ]?\s*(\d+(?:\.\d+)?)\s*(ms|s)?$")
SENTENCE = re.compile(r"(?<=[.!?…])\s+")


def spell_numbers(text):
    """The model misreads digits about one time in ten, so write them as words."""
    from num2words import num2words

    def money(m):
        unit = {"$": "dollars", "£": "pounds", "€": "euros"}[m.group(1)]
        return f"{m.group(2)} {unit}"

    def one(m):
        raw = m.group(0).replace(",", "")
        if "." in raw:
            return num2words(float(raw))
        value = int(raw)
        if len(raw) == 4 and 1100 <= value <= 2099 and "," not in m.group(0):
            return num2words(value, to="year")
        return num2words(value)

    # pause hints keep their digits
    parts = re.split(r"(<p:\d+>)", text)
    for i in range(0, len(parts), 2):
        t = re.sub(r"([$£€])(\d[\d,]*(?:\.\d+)?)", money, parts[i])
        t = re.sub(r"(\d)\s*%", r"\1 percent", t)
        t = re.sub(r"\b(\d{1,2}):(\d{2})\b",
                   lambda m: f"{m[1]} " + ("o'clock" if m[2] == "00" else ("oh " + m[2][1] if m[2][0] == "0" else m[2])), t)
        t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: num2words(int(m[1]), to="ordinal"), t)
        parts[i] = re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", one, t)
    return "".join(parts)


def chunk(text, limit=220, sentences=2):
    """One to two sentences per generation: the model makes more mistakes on long input."""
    out, current, count = [], "", 0
    for s in SENTENCE.split(text.strip()):
        while len(s) > limit:  # a run-on sentence: cut at a comma, else at a space
            cut = max(s.rfind(c, 40, limit) for c in ",;:")
            if cut < 0:
                cut = s.rfind(" ", 40, limit)
            if cut < 0:
                break
            if current:
                out.append(current)
                current, count = "", 0
            out.append(s[:cut + 1].strip())
            s = s[cut + 1:].strip()
        if current and (count >= sentences or len(current) + len(s) > limit):
            out.append(current)
            current, count = "", 0
        current, count = f"{current} {s}".strip(), count + 1
    if current:
        out.append(current)
    return out


def _tone(value):
    value = " ".join(value.replace("_", " ").split()).strip("()").strip()
    low = value.lower()
    return low if low in PRESETS else value.replace("(", "").replace(")", "")


def parse(script, voice="female", tone="normal", numbers=True):
    """Return [("say", voice_id, tone, text) | ("silence", seconds)]. Tags stay in force until changed."""
    voice = VOICE_NAMES.get(str(voice).strip().lower())
    if voice is None:
        raise ValueError("Voice must be female or male.")
    tone = _tone(str(tone)) or "normal"
    for hint, token in HINTS.items():
        script = re.sub(r"\{\s*%s\s*\}" % hint, f" {token} ", script, flags=re.I)

    events = []
    pieces = TAG.split(script)  # text, tag, text, tag, ...
    for i, piece in enumerate(pieces):
        if i % 2 == 0:
            text = " ".join(piece.split())
            if not re.sub(r"<p:\d+>|\W", "", text):
                continue
            if numbers:
                text = spell_numbers(text)
            for c in chunk(text):
                lead = re.match(r"(?:<p:\d+>\s*)+", c)
                if lead:  # a pause hint at the start of a line garbles the first words: use real silence
                    events.append(("silence", sum(int(n) for n in re.findall(r"\d+", lead[0])) / 1000))
                    c = c[lead.end():]
                events.append(("say", voice, tone, c))
            continue
        tag = piece.strip()
        m = PAUSE.match(tag.lower())
        if m:
            seconds = float(m[1]) / (1000 if m[2] == "ms" else 1)
            events.append(("silence", min(seconds, 10.0)))
            continue
        if tag.lower().startswith("style:"):
            tone = _tone(tag[6:]) or "normal"
            continue
        head, _, rest = tag.partition(",")
        if head.strip().lower() in VOICE_NAMES:
            voice = VOICE_NAMES[head.strip().lower()]
            if rest.strip():
                tone = _tone(rest)
        elif tag:
            tone = _tone(tag)
    if not any(e[0] == "say" for e in events):
        raise ValueError("There is nothing to say. Write some words outside the {tags}.")
    return events
