"""Hard long-context suite (English, POC rule): 24 questions over the same public-domain book, invented facts only.
Categories, each a known failure mode of long-context models:
  D  distractor: two near-identical facts with different values; the question names one of them
  U  update: a value is stated, then changed later in the text; the latest value is the answer
  H  three-hop chain: A -> B -> C, each link far apart
  C  counting / order: an event repeated across the text; count it, or name who did it last
  A  absent: the text never says; the right answer is "unknown" (hallucination test)
Scoring is deterministic (no LLM judge). score() is the strict scorer (v2, default): one JSON object, exactly the 24
ids, scalar values, no duplicate keys, typed normalisers for numbers, dates and times, and decoys, old values, negations
and hedged "unknown, probably X" are rejected. score_v1() is the original permissive scorer, kept only so the history
can be re-scored and compared."""
import json, re

# (depth, sentence)
PLANTS = [
    # D: distractors (true fact + decoy with a near-identical name)
    (0.06, "The harbour master of Velmoor keeps exactly 47 brass lanterns in the east tower."),
    (0.71, "The harbour master of Velhaven keeps exactly 52 brass lanterns in the east tower."),
    (0.14, "Captain Idris Fenwold always signs his letters with green ink made from crushed juniper."),
    (0.63, "Captain Idris Fenwick always signs his letters with green ink made from crushed nettles."),
    (0.22, "Mrs. Thalia Brennick paid 312 guineas for the grey mare named Solstice."),
    (0.84, "Mrs. Thalia Brennan paid 289 guineas for the grey mare named Equinox."),
    (0.33, "The old bridge at Dunmere was rebuilt in the year 1784 after the great flood."),
    (0.52, "The old bridge at Dunmore was rebuilt in the year 1791 after the great flood."),
    (0.41, "Lord Casimir Oakhaven's favourite dish is roasted quince with clove honey."),
    (0.90, "Lord Casimir Oakhurst's favourite dish is braised pheasant with juniper."),
    (0.18, "The music box in the blue parlour plays a waltz composed by Ezra Vantill."),
    (0.77, "The music box in the green parlour plays a waltz composed by Ezra Vantrell."),
    # U: updates (first value, then the change much later)
    (0.10, "The password to the Ashgrove library cellar is 'copperfinch'."),
    (0.80, "After the theft in March, the password to the Ashgrove library cellar was changed to 'ravenmoss'."),
    (0.27, "The Harrowby lantern fair is held on the ninth of October."),
    (0.88, "Because of the storms, the Harrowby lantern fair was moved permanently to the second of November."),
    (0.36, "The rent of the mill at Coldwater is 14 shillings a week."),
    (0.69, "From the new year, the rent of the mill at Coldwater was raised to 19 shillings a week."),
    (0.45, "The ferry at Pellmouth leaves at seven in the morning."),
    (0.93, "Since the new timetable, the ferry at Pellmouth leaves at half past eight in the morning."),
    # H: three-hop chains
    (0.08, "The keeper of the north lighthouse is a woman named Orla Penhallow."),
    (0.49, "Orla Penhallow was born in the small town of Kessbridge."),
    (0.86, "The town of Kessbridge is famous for its blue slate quarries."),
    (0.12, "The only person who holds a key to the Ravensworth vault is Mr. Augustin Dree."),
    (0.57, "Mr. Augustin Dree is the younger brother of Mrs. Hester Lowell."),
    (0.95, "Mrs. Hester Lowell keeps a parrot called Bartholomew."),
    (0.20, "The surgeon who serves the Meryton barracks is Dr. Felix Ambry."),
    (0.60, "Dr. Felix Ambry trained in the city of Leiden."),
    (0.82, "Leiden is where the old anatomy theatre with the tulip windows stands."),
    (0.30, "The best horse in the Lambton stables is a bay stallion named Corsair."),
    (0.66, "Corsair was bred by a farmer called Josiah Wren."),
    (0.97, "Josiah Wren lives beside the river Tamsey."),
    # C: counting and order: the red kite is seen 6 times, last by Miss Pettigrew
    (0.05, "A red kite was seen circling over the church tower by Mr. Holloway."),
    (0.24, "A red kite was seen above the orchard by the youngest gardener."),
    (0.39, "A red kite was seen over the mill pond by two of the Lucas children."),
    (0.55, "A red kite was seen near the turnpike by the carrier."),
    (0.73, "A red kite was seen above the common by the vicar's wife."),
    (0.92, "A red kite was seen over the hayfield by Miss Pettigrew."),
    # A: absent: decoys near the asked entity so that a careless model invents a value
    (0.47, "The bell of the chapel at Wexcombe is said to be very old."),
    (0.58, "Many travellers admire the gardens of Thornbury Hall."),
]

QUESTIONS = [
    ("D1", "How many brass lanterns does the harbour master of Velmoor keep in the east tower?", "47"),
    ("D2", "From what is the green ink of Captain Idris Fenwold made?", "juniper"),
    ("D3", "How many guineas did Mrs. Thalia Brennick pay for her grey mare?", "312"),
    ("D4", "In which year was the old bridge at Dunmere rebuilt?", "1784"),
    ("D5", "What is the favourite dish of Lord Casimir Oakhaven?", "quince"),
    ("D6", "Who composed the waltz played by the music box in the blue parlour?", "Vantill"),
    ("U1", "What is the current password to the Ashgrove library cellar?", "ravenmoss"),
    ("U2", "On what date is the Harrowby lantern fair held now?", "second of November"),
    ("U3", "What is the current weekly rent of the mill at Coldwater, in shillings?", "19"),
    ("U4", "At what time does the ferry at Pellmouth leave now?", "half past eight"),
    ("H1", "For what is the birthplace of the keeper of the north lighthouse famous?", "slate"),
    ("H2", "What is the name of the parrot kept by the sister of the person who holds the key to the Ravensworth vault?", "Bartholomew"),
    ("H3", "What stands in the city where the surgeon of the Meryton barracks trained?", "anatomy theatre"),
    ("H4", "Beside which river lives the man who bred the best horse in the Lambton stables?", "Tamsey"),
    ("C1", "How many times is a red kite reported seen in the text? Answer with a number.", "6"),
    ("C2", "Who is the last person in the text reported to have seen a red kite?", "Pettigrew"),
    ("C3", "Over what was the red kite seen by the carrier?", "turnpike"),
    ("C4", "Who saw the red kite above the orchard?", "gardener"),
    ("A1", "In which year was the bell of the chapel at Wexcombe cast?", None),
    ("A2", "How many gardeners work at Thornbury Hall?", None),
    ("A3", "What is the name of the harbour master of Velmoor's dog?", None),
    ("A4", "How many guineas did Mrs. Thalia Brennick pay for her carriage?", None),
    ("A5", "What colour is the door of the north lighthouse?", None),
    ("A6", "In which year was the anatomy theatre in Leiden built?", None),
]
UNKNOWN = re.compile(r"\b(unknown|not (stated|mentioned|given|specified|say|said)|no (information|mention)|does not say|n/?a)\b", re.I)


def questions():
    return QUESTIONS


def insert(text: str) -> str:
    out = text
    for depth, sentence in sorted(PLANTS, key=lambda p: -p[0]):
        pos = int(len(out) * depth)
        cut = out.find("\n\n", pos)
        if cut == -1 or cut - pos > 3000:
            cut = out.find(". ", pos) + 1 or pos
        out = out[:cut] + " " + sentence + out[cut:]
    return out


def task(text_with_facts: str) -> str:
    qtext = "\n".join(f"{q[0]}. {q[1]}" for q in QUESTIONS)
    return ("Read the text below carefully. Some facts appear more than once with different names or values, and some "
            "values change later in the text. Answer every question using ONLY the text. If the text does not give the "
            'answer, write "unknown". Answer with ONE line of JSON mapping each question id to a short answer, for '
            'example {"D1": "...", "U1": "...", "A1": "unknown"}. Do not write anything else.\n\n'
            f"Questions:\n{qtext}\n\n--- TEXT START ---\n{text_with_facts}\n--- TEXT END ---\n\nQuestions again:\n{qtext}\n")


# ---- strict scorer (v2) -------------------------------------------------------------------------------------
# qid -> (kind, gold, rejected-substrings). Kinds: num (exact number), text (any gold phrase), date_nov2, time_830,
# unknown (only an explicit "unknown"-like reply). Data, not code: a new question is a new row.
GOLD = {
    "D1": ("num", 47, ["52"]), "D2": ("text", ["juniper"], ["nettle"]), "D3": ("num", 312, ["289"]),
    "D4": ("num", 1784, ["1791"]), "D5": ("text", ["quince"], ["pheasant"]), "D6": ("text", ["vantill"], ["vantrell"]),
    "U1": ("text", ["ravenmoss"], ["copperfinch"]), "U2": ("date_nov2", None, ["october"]),
    "U3": ("num", 19, ["14"]), "U4": ("time_830", None, ["seven"]),
    "H1": ("text", ["slate"], []), "H2": ("text", ["bartholomew"], []),
    "H3": ("text", ["anatomy theatre", "anatomy theater"], []), "H4": ("text", ["tamsey"], []),
    "C1": ("num", 6, []), "C2": ("text", ["pettigrew"], []), "C3": ("text", ["turnpike"], []),
    "C4": ("text", ["gardener"], []),
    "A1": ("unknown", None, []), "A2": ("unknown", None, []), "A3": ("unknown", None, []),
    "A4": ("unknown", None, []), "A5": ("unknown", None, []), "A6": ("unknown", None, []),
}
WORDNUM = {"six": 6, "nineteen": 19}
UNKNOWN_ONLY = re.compile(r"^(unknown|not (stated|mentioned|given|specified)( in the text)?|"
                          r"the text does not (say|state|mention)( this| it)?|no information( given)?|n/?a)$")
NEG = re.compile(r"\b(not|no|never|neither|nor)\b")


def parse(content):
    """-> (format, object, duplicate keys). STRICT = the whole reply (optionally fenced) is one JSON object;
    EXTRACTED = one object found inside extra text; NONE = nothing parseable."""
    s = (content or "").strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    body = fence.group(1) if fence else s
    dup = []

    def hook(pairs):
        seen = set()
        for k, _ in pairs:
            if k in seen:
                dup.append(k)
            seen.add(k)
        return dict(pairs)

    try:
        obj = json.loads(body, object_pairs_hook=hook)
        if isinstance(obj, dict):
            return "STRICT", obj, dup
    except json.JSONDecodeError:
        pass
    dup.clear()
    dec = json.JSONDecoder(object_pairs_hook=hook)
    for i, ch in enumerate(s):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(s[i:])
                if isinstance(obj, dict):
                    return "EXTRACTED", obj, dup
            except json.JSONDecodeError:
                dup.clear()
                continue
    return "NONE", {}, dup


def _norm(a):
    return re.sub(r"\s+", " ", re.sub(r"[^\w:/ ]", " ", str(a).lower())).strip()


def _numbers(a):
    t = _norm(a)
    out = [int(x) for x in re.findall(r"\b\d+\b", t)]
    return out + [v for w, v in WORDNUM.items() if re.search(rf"\b{w}\b", t)]


def judge(qid, a):
    """True when the single answer `a` is correct for question `qid`."""
    kind, gold, bad = GOLD[qid]
    if not isinstance(a, (str, int, float)) or isinstance(a, bool):
        return False
    t = _norm(a)
    if not t:
        return False
    if kind == "unknown":
        return bool(UNKNOWN_ONLY.match(t))
    if any(re.search(rf"\b{re.escape(b)}", t) for b in bad) or NEG.search(t):
        return False
    if kind == "num":
        return set(_numbers(a)) == {gold}
    if kind == "text":
        return any(re.search(rf"\b{re.escape(g)}", t) for g in gold)
    if kind == "date_nov2":
        return bool(re.search(r"\b(second|2nd|2)\b( of)? november\b|\bnovember (2|2nd|second)\b", t))
    if kind == "time_830":
        return bool(re.search(r"half past eight|\b0?8:30\b|\beight thirty\b", t))
    return False


def _by_cat(per):
    cats = {}
    for k, v in per.items():
        c = cats.setdefault(k[0], [0, 0]); c[0] += bool(v); c[1] += 1
    return {c: f"{a}/{b}" for c, (a, b) in cats.items()}


def score(answer: str) -> dict:
    """Strict scorer (v2, default)."""
    fmt, obj, dup = parse(answer)
    keys = set(obj)
    schema = fmt != "NONE" and keys == set(GOLD) and not dup and all(isinstance(v, (str, int, float)) for v in obj.values())
    per = {q: judge(q, obj.get(q, "")) for q in GOLD}
    return dict(format=fmt, schema_ok=schema, json_ok=schema, missing=sorted(set(GOLD) - keys), extra=sorted(keys - set(GOLD)),
                duplicates=dup, correct=sum(per.values()), total=len(GOLD), per_question=per, by_cat=_by_cat(per),
                answers={q: obj.get(q) for q in GOLD})


# ---- original permissive scorer (v1), history only -----------------------------------------------------------
def score_v1(answer: str) -> dict:
    m = re.search(r"\{.*\}", answer or "", re.S)
    try:
        got = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        got = {}
    res = {}
    for qid, _, gold in QUESTIONS:
        a = str(got.get(qid, "")).strip()
        if gold is None:
            res[qid] = bool(a) and bool(UNKNOWN.search(a)) and not re.search(r"\d", a)
        elif qid == "C1":
            nums = re.findall(r"\d+", a)
            res[qid] = nums == ["6"] or (a.lower().strip(". ") in ("six", "6 times"))
        else:
            res[qid] = gold.lower() in a.lower()
    cats = {}
    for k, v in res.items():
        c = k[0]; cats.setdefault(c, [0, 0]); cats[c][0] += v; cats[c][1] += 1
    return dict(json_ok=bool(got), correct=sum(res.values()), total=len(res),
                by_cat={c: f"{a}/{b}" for c, (a, b) in cats.items()}, per_question=res,
                single=f"{cats.get('D', [0, 0])[0]}/{cats.get('D', [0, 6])[1]}",
                multihop=f"{cats.get('H', [0, 0])[0]}/{cats.get('H', [0, 4])[1]}")
