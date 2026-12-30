"""Deterministic scorer for the generated corpus (no LLM judge).

score(answer_text, questions) -> {format, schema_ok, missing, extra, duplicates, correct, total, per_question, by_type,
answers}.  It generalises remote/needles_hard.py (v2): same strict JSON handling (one object, exact ids, scalar values,
no duplicate keys; STRICT = whole reply is the object, EXTRACTED = found inside extra text, NONE) and the same
rejections (decoy/old values, negations, hedged "unknown, probably X"), now driven by the question records of a
generated document (gold_kind, gold, accept, reject) instead of a hard-coded table.

Typed normalisers: number (digits, thousands commas, number words up to 999,999), date (ISO, "9 March 1814",
"March 9, 1814", "the ninth of March 1814", unambiguous dd/mm/yyyy), time (24h "07:45", "7:45 am", "half past
eight in the morning", "a quarter to five", "ten past six" ...), text (any accepted phrase), unknown.
by_type[type] = {"correct": a, "total": b}.
"""
import os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "remote"))
from needles_hard import NEG, _norm, parse   # noqa: E402  (reused: strict JSON parsing and text normaliser)

MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
     "december"])}
MONTHS.update({m[:3]: v for m, v in list(MONTHS.items())})
MONTHS.update({"sept": 9})
MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))

UNITS = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
     "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
TENS = {w: 10 * (i + 2) for i, w in enumerate(["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"])}
NUMW = set(UNITS) | set(TENS) | {"hundred", "thousand"}
ORD = {w: i + 1 for i, w in enumerate(
    ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
     "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth",
     "twentieth"])}
ORD.update({f"twenty {w}": 20 + i + 1 for i, w in enumerate(
    ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"])})
ORD.update({"thirtieth": 30, "thirty first": 31})

UNKNOWN_ONLY = re.compile(
    r"^(unknown|not (stated|mentioned|given|specified|provided|available)( in the text)?|"
    r"the text does not (say|state|mention|give|specify|provide)( this| it| the answer| that| anything)?|"
    r"no information( given| provided| available)?|not available|n/?a|cannot be determined|unanswerable)$")
HEDGE = re.compile(r"\b(probably|maybe|perhaps|possibly|might|likely|guess|unsure|uncertain|approximately|roughly|"
                   r"around|about|unknown|unclear)\b")


# ---------------------------------------------------------------------------------------------------- normalisers
def clean(a):
    s = str(a).lower().replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"\b([ap])\.m\.?", r"\1m", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"[-\u2013\u2014]", " ", s)
    s = re.sub(r"[^\w:/.' ]", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def numbers_in(a):
    """All numeric values in the answer: digits and number words (forty-seven, one hundred and five)."""
    t = clean(a)
    vals = []
    for m in re.finditer(r"\d+(?:\.\d+)?", t):
        v = float(m.group())
        vals.append(int(v) if v == int(v) else v)
    toks = re.findall(r"[a-z]+", re.sub(r"\d+(?:\.\d+)?", " | ", t))
    i = 0
    while i < len(toks):
        if toks[i] in NUMW:
            total = cur = 0
            j = i
            while j < len(toks):
                w = toks[j]
                if w in UNITS:
                    cur += UNITS[w]
                elif w in TENS:
                    cur += TENS[w]
                elif w == "hundred":
                    cur = max(cur, 1) * 100
                elif w == "thousand":
                    total += max(cur, 1) * 1000
                    cur = 0
                elif w == "and" and j > i and j + 1 < len(toks) and toks[j + 1] in NUMW:
                    pass
                else:
                    break
                j += 1
            vals.append(total + cur)
            i = j
        else:
            i += 1
    return vals


def dates_in(a):
    """Set of ISO dates found in the answer (full day-month-year only)."""
    raw = str(a).lower()
    out = {f"{y}-{int(m):02d}-{int(d):02d}" for y, m, d in re.findall(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", raw)}
    t = clean(raw)
    if any(m in t for m in MONTHS):
        for w in sorted(ORD, key=len, reverse=True):
            t = re.sub(rf"\b{w}\b", str(ORD[w]), t)
    pats = [(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({MONTH_RE})\b ?(\d{{4}})\b", "dmy"),
            (rf"\b({MONTH_RE})\b (\d{{1,2}})(?:st|nd|rd|th)? (\d{{4}})\b", "mdy")]
    for pat, order in pats:
        for m in re.finditer(pat, t):
            d, mo, y = (m.group(1), m.group(2), m.group(3)) if order == "dmy" else (m.group(2), m.group(1), m.group(3))
            if 1 <= int(d) <= 31:
                out.add(f"{y}-{MONTHS[mo]:02d}-{int(d):02d}")
    for a1, b1, y in re.findall(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", t):
        a1, b1 = int(a1), int(b1)
        if a1 > 12 >= b1:
            out.add(f"{y}-{b1:02d}-{a1:02d}")
        elif b1 > 12 >= a1:
            out.add(f"{y}-{a1:02d}-{b1:02d}")
    return out


HW = "|".join(sorted([w for w in UNITS if 1 <= UNITS[w] <= 12], key=len, reverse=True))
HOURS = {w: UNITS[w] for w in UNITS if 1 <= UNITS[w] <= 12}


def times_in(a):
    """Set of (hour, minute, exact) candidates. exact=False means the hour is a 12-hour clock reading (am/pm unknown)."""
    t = clean(a)
    marker = None
    if re.search(r"\bmorning\b|\bam\b", t):
        marker = "am"
    if re.search(r"\bafternoon\b|\bevening\b|\bnight\b|\bpm\b", t):
        marker = "pm" if marker is None else "both"
    res = set()

    def add(h, m, exact, mk=None):
        mk = mk or marker
        if not exact and mk in ("am", "pm"):
            h, exact = (h % 12) + (12 if mk == "pm" else 0), True
        res.add((h, m, exact))

    hhmm = re.compile(r"\b(\d{1,2}):(\d{2})\b ?(am|pm)?")
    for m in hhmm.finditer(t):
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 23 or mi > 59:
            continue
        exact = h >= 13 or m.group(1).startswith("0") or h == 0
        add(h, mi, exact, m.group(3))
    # each reading is consumed once: the minutes of "2:10 pm" must not be read again as a bare "10 pm"
    bare = hhmm.sub(" ", t)
    for m in re.finditer(r"\b(\d{1,2}) ?(am|pm)\b", bare):
        if 1 <= int(m.group(1)) <= 12:
            add(int(m.group(1)), 0, False, m.group(2))
    for m in re.finditer(rf"\bhalf past ({HW})\b", t):
        add(HOURS[m.group(1)], 30, False)
    for m in re.finditer(rf"\bquarter past ({HW})\b", t):
        add(HOURS[m.group(1)], 15, False)
    for m in re.finditer(rf"\bquarter to ({HW})\b", t):
        add((HOURS[m.group(1)] - 1) or 12, 45, False)
    for m in re.finditer(rf"\b({HW}|\d{{1,2}}) o'?clock\b", t):
        h = HOURS.get(m.group(1)) or int(m.group(1))
        if 1 <= h <= 12:
            add(h, 0, False)
    for m in re.finditer(rf"\b(five|ten|twenty|twenty five) (past|to) ({HW})\b", t):
        k = {"five": 5, "ten": 10, "twenty": 20, "twenty five": 25}[m.group(1)]
        h = HOURS[m.group(3)]
        add(h, k, False) if m.group(2) == "past" else add((h - 1) or 12, 60 - k, False)
    for m in re.finditer(rf"\b({HW}) (fifteen|thirty|forty five)\b", t):
        add(HOURS[m.group(1)], {"fifteen": 15, "thirty": 30, "forty five": 45}[m.group(2)], False)
    return res


def time_matches(cand, gold):
    gh, gm = (int(x) for x in gold.split(":"))
    h, m, exact = cand
    return m == gm and (h == gh if exact else h % 12 == gh % 12)


# ---------------------------------------------------------------------------------------------------- judge
def _same_number(a, b):
    return abs(float(a) - float(b)) < 1e-9


def judge(q, a):
    """True when the single answer `a` is correct for question record `q`."""
    if not isinstance(a, (str, int, float)) or isinstance(a, bool):
        return False
    kind, gold = q["gold_kind"], q["gold"]
    t = _norm(a)
    if not t:
        return False
    if kind == "unknown":
        return bool(UNKNOWN_ONLY.match(t))
    if NEG.search(t) or HEDGE.search(t):
        return False
    if kind == "number":
        vals = numbers_in(a)
        return bool(vals) and all(_same_number(v, gold) for v in vals)
    if kind == "date":
        ds = dates_in(a)
        return bool(ds) and ds == {gold}
    if kind == "time":
        cands = times_in(a)
        return bool(cands) and all(time_matches(c, gold) for c in cands)
    if kind == "text":
        tc = clean(a)
        if any(re.search(rf"\b{re.escape(clean(b))}", tc) for b in q.get("reject", []) if isinstance(b, str)):
            return False
        return any(re.search(rf"\b{re.escape(clean(g))}\b", tc) for g in (q.get("accept") or [gold]))
    return False


def score(answer_text, questions):
    fmt, obj, dup = parse(answer_text)
    ids = [q["id"] for q in questions]
    keys = set(obj)
    schema = (fmt != "NONE" and keys == set(ids) and not dup
              and all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in obj.values()))
    per = {q["id"]: judge(q, obj.get(q["id"], "")) for q in questions}
    by_type = {}
    for q in questions:
        c = by_type.setdefault(q["type"], {"correct": 0, "total": 0})
        c["correct"] += bool(per[q["id"]])
        c["total"] += 1
    return dict(format=fmt, schema_ok=schema, missing=sorted(set(ids) - keys), extra=sorted(keys - set(ids)),
                duplicates=dup, correct=sum(per.values()), total=len(ids), per_question=per, by_type=by_type,
                answers={i: obj.get(i) for i in ids})


if __name__ == "__main__":
    import json
    doc = json.load(open(sys.argv[1]))
    print(json.dumps(score(open(sys.argv[2]).read(), doc["questions"]), indent=1))
