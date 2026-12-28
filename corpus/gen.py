"""Seeded generator of long-context test documents (English).

A document = real source prose (English Wikipedia, CC BY-SA 4.0, see ATTRIBUTION.md) + invented facts planted at
controlled depths + 24 questions with programmatic gold answers.  Same master seed + same arguments = byte-identical
output (own SplitMix64 PRNG, no dependency on the Python `random` module, no wall-clock, no set/dict ordering leaks).

Seed tree: master seed -> sha256 -> one derived seed per concern: source selection, entities, placement, questions,
ordering.  The fact plan depends only on (master seed), never on the scenario, size or domain, so the same seed gives
the SAME facts and questions in scenarios A..E (a matched, paired design).

Scenarios (the same blocks, different arrangement):
  A  one domain only (separate matched corpus per domain)      B  8 domains in contiguous sections
  C  B's paragraphs interleaved round-robin by paragraph       D  B's sentences interleaved round-robin by sentence
  E  like B, but ~45 % of each section is code, tables and synthetic logs (generated here, no licence issue)
Question types, 4 each (24): direct, distractor, update, hop (three-hop), count, absent.
gold_kind in {number, text, date, time, unknown}.

CLI:  python3 corpus/gen.py pilot            regenerate corpus/out/ (pilot set) and MANIFEST.json
      python3 corpus/gen.py tier1            Tier 1 set: seeds 1001-1006 x scenarios A-E x sizes 8k/16k/32k (90 documents)
      python3 corpus/gen.py one --scenario B --size 8k --seed 7 [--domain history] [--out DIR]
"""
import argparse, functools, hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN_VERSION = "corpus-gen-1.0"
DOMAINS = ["history", "law", "medicine", "economics", "mathematics", "engineering", "software", "geography"]
DOMAIN_DIRS = {"history": "history", "law": "law", "medicine": "medicine", "economics": "economics",
               "mathematics": "mathematics", "engineering": "engineering", "software": "software",
               "geography": "geography"}
# words per size target (about 1.38 tokens per word of English prose; the harness verifies tokens per model)
SIZES = {"2k": 1450, "8k": 5800, "16k": 11600, "32k": 23200}
SCENARIOS = ["A", "B", "C", "D", "E"]
TYPES = ["direct", "distractor", "update", "hop", "count", "absent"]
COMPANION_OFFSET = 0.35        # fixed distance between a fact and its distractor / old value / previous hop
M64 = (1 << 64) - 1

INSTRUCTIONS = (
    "Read the text below carefully. Answer every question using ONLY the text. If the text does not give the answer, "
    'write "unknown". Some facts appear more than once with similar names or values, and some values are updated '
    "later: when a value is updated, the answer is the most recent one (the latest date or the highest revision "
    "number). Answer with ONE line of JSON mapping each question id to a short answer, for example "
    '{"Q01": "...", "Q02": "unknown"}. Do not write anything else.')


# ---------------------------------------------------------------------------------------------------- PRNG
class Rng:
    """SplitMix64: published algorithm, fixed output for a fixed seed on every platform and Python version."""

    def __init__(self, seed):
        self.s = seed & M64

    def u64(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def below(self, n):
        limit = (1 << 64) - ((1 << 64) % n)
        while True:
            x = self.u64()
            if x < limit:
                return x % n

    def rand(self):
        return (self.u64() >> 11) / float(1 << 53)

    def randint(self, a, b):
        return a + self.below(b - a + 1)

    def choice(self, seq):
        return seq[self.below(len(seq))]

    def shuffle(self, seq):
        for i in range(len(seq) - 1, 0, -1):
            j = self.below(i + 1)
            seq[i], seq[j] = seq[j], seq[i]
        return seq

    def sample(self, seq, k):
        return self.shuffle(list(seq))[:k]


def derive(master, label):
    h = hashlib.sha256(f"{GEN_VERSION}:{master}:{label}".encode()).digest()
    return int.from_bytes(h[:8], "big")


# ---------------------------------------------------------------------------------------------------- sources
def words_of(s):
    return len(s.split())


def split_sentences(par):
    return [x for x in re.split(r'(?<=[a-z0-9\)\]"][.!?])\s+(?=[A-Z"])', par) if x]


@functools.lru_cache(maxsize=1)
def load_sources():
    """{domain: [(title, [paragraph, ...]), ...]} in manifest order (deterministic)."""
    man = json.load(open(os.path.join(HERE, "sources", "MANIFEST.json"), encoding="utf-8"))
    out = {d: [] for d in DOMAINS}
    for m in man:
        txt = open(os.path.join(HERE, m["file"]), encoding="utf-8").read()
        out[m["domain"]].append((m["title"], [p for p in txt.split("\n\n") if p.strip()]))
    return out


@functools.lru_cache(maxsize=1)
def source_vocab():
    """All lowercase alphabetic tokens of all sources: fictional tokens must not be in it."""
    v = set()
    for arts in load_sources().values():
        for _, pars in arts:
            for p in pars:
                v.update(re.findall(r"[a-z]+", p.lower()))
    return frozenset(v)


# ---------------------------------------------------------------------------------------------------- entities
SYL = ["bra", "cal", "den", "el", "fen", "gor", "hal", "ist", "jor", "kes", "lan", "mor", "nev", "ors", "pel", "quen",
       "ras", "sel", "tor", "ul", "vel", "wex", "yar", "zan", "bren", "cor", "dro", "fal", "gan", "hov", "ket", "lur",
       "mir", "nol", "pra", "rov", "sim", "tav", "vor", "wil"]
PLACE_SUF = ["moor", "haven", "mere", "wick", "ford", "combe", "bridge", "thorpe", "stead", "wold", "marsh", "dale"]
SURN_SUF = ["wold", "wick", "ley", "rell", "hurst", "ton", "brook", "well", "worth", "stone", "mont", "ridge"]
GIVEN = ["Idris", "Thalia", "Casimir", "Orla", "Augustin", "Hester", "Felix", "Josiah", "Mirela", "Ansel", "Delphine",
         "Torben", "Lucan", "Odette", "Basil", "Cordelia", "Emeric", "Fenella", "Gideon", "Isolde", "Jasper", "Keziah",
         "Leopold", "Marguerite", "Nestor", "Ottoline", "Percival", "Rosalind", "Silas", "Tamsin"]
TITLES = ["Captain", "Mrs.", "Lord", "Dr.", "Miss", "Mr.", "Sir", "Lady", "Professor", "Colonel"]
ROLES = ["harbour master", "registrar", "chief surveyor", "archivist", "quartermaster", "warden", "treasurer",
         "chief engineer"]
WORD_A = ["raven", "copper", "ember", "frost", "amber", "cinder", "willow", "ivory", "saffron", "thistle", "umber",
          "velvet", "walnut", "yarrow", "zephyr", "garnet", "heron", "indigo", "juniper", "kestrel", "lichen",
          "marble", "nettle", "opal", "pewter", "quartz", "russet", "sable", "tallow", "violet"]
WORD_B = ["moss", "finch", "glow", "thorn", "wick", "bloom", "crest", "dust", "fern", "gale", "hollow", "knot", "loom",
          "mist", "oak", "pine", "quill", "reed", "shade", "tide", "vale", "wren", "yoke", "bark", "cloud", "drift",
          "flint", "grove", "husk", "iris"]
BIRD_PRE = ["ash", "dun", "reed", "slate", "coal", "fern", "salt", "marsh", "peat", "rust", "silt", "tarn"]
BIRD_SUF = ["finch", "lark", "wren", "tern", "crake", "pipit", "shrike", "linnet", "plover", "swift"]
SITES = ["church tower", "orchard", "mill pond", "turnpike", "common", "hayfield", "quarry", "causeway", "weir",
         "ferry landing"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
HOUR_WORDS = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]


def cap(s):
    return s[0].upper() + s[1:]


def article(w):
    return "An" if w[0] in "aeiou" else "A"


class Ents:
    """Invented names. Every invented token is checked against the source vocabulary and against earlier tokens."""

    def __init__(self, rng):
        self.r = rng
        self.vocab = source_vocab()
        self.used = set()

    def _ok(self, *toks):
        low = [t.lower() for t in toks]
        return all(t not in self.vocab and t not in self.used for t in low) and len(set(low)) == len(low)

    def _take(self, *toks):
        self.used.update(t.lower() for t in toks)

    def _stem(self):
        return cap(self.r.choice(SYL) + self.r.choice(SYL))

    def place(self):
        while True:
            p = self._stem() + self.r.choice(PLACE_SUF)
            if self._ok(p):
                self._take(p)
                return p

    def place_pair(self):
        while True:
            st = self._stem()
            a, b = self.r.sample(PLACE_SUF, 2)
            if self._ok(st + a, st + b):
                self._take(st + a, st + b)
                return st + a, st + b

    def surname(self):
        while True:
            s = self._stem() + self.r.choice(SURN_SUF)
            if self._ok(s):
                self._take(s)
                return s

    def surname_pair(self):
        while True:
            st = self._stem()
            a, b = self.r.sample(SURN_SUF, 2)
            if self._ok(st + a, st + b):
                self._take(st + a, st + b)
                return st + a, st + b

    def person(self):
        return f"{self.r.choice(GIVEN)} {self.surname()}"

    def titled(self):
        return f"{self.r.choice(TITLES)} {self.person()}"

    def word(self):
        while True:
            w = self.r.choice(WORD_A) + self.r.choice(WORD_B)
            if self._ok(w):
                self._take(w)
                return w

    def species_pair(self):
        while True:
            pre = self.r.choice(BIRD_PRE)
            a, b = self.r.sample(BIRD_SUF, 2)
            if self._ok(pre + a, pre + b):
                self._take(pre + a, pre + b)
                return pre + a, pre + b


# ---------------------------------------------------------------------------------------------------- values
def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def render_date(iso, style):
    y, m, d = (int(x) for x in iso.split("-"))
    if style == 0:
        return f"{d} {MONTHS[m - 1]} {y}"
    if style == 1:
        return f"{MONTHS[m - 1]} {d}, {y}"
    return f"the {ordinal(d)} of {MONTHS[m - 1]} {y}"


def period(h):
    return "morning" if h < 12 else "afternoon" if h < 17 else "evening"


def render_time(hhmm, style):
    h, m = (int(x) for x in hhmm.split(":"))
    h12 = h % 12
    if style == 0:
        return hhmm
    if style == 1:
        return f"{h12 or 12}:{m:02d} in the {period(h)}"
    if m == 0:
        body = f"{HOUR_WORDS[h12]} o'clock"
    elif m == 15:
        body = f"a quarter past {HOUR_WORDS[h12]}"
    elif m == 30:
        body = f"half past {HOUR_WORDS[h12]}"
    elif m == 45:
        body = f"a quarter to {HOUR_WORDS[(h + 1) % 12]}"
    else:
        return f"{h12 or 12}:{m:02d} in the {period(h)}"
    return f"{body} in the {period(h)}"


def new_date(r, avoid=()):
    while True:
        iso = f"{r.randint(1650, 1949)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"
        if all(iso[:4] != a[:4] and iso[5:7] != a[5:7] for a in avoid):
            return iso


def new_time(r, avoid=()):
    while True:
        t = f"{r.randint(6, 20):02d}:{r.choice([0, 15, 30, 45, 10, 20, 40, 50]):02d}"
        if all(t[3:] != a[3:] or int(t[:2]) % 12 != int(a[:2]) % 12 for a in avoid):
            return t


def new_number(r, lo, hi, avoid=()):
    while True:
        n = r.randint(lo, hi)
        if all(abs(n - a) >= 3 for a in avoid):
            return n


# ---------------------------------------------------------------------------------------------------- templates
THINGS = ["brass lanterns", "copper keys", "oak ledgers", "signal flags", "iron seals", "glass floats", "wax tablets",
          "bronze bells"]
OBJECTS = ["the grey mare", "the oak desk", "the iron safe", "the river barge", "the brass telescope"]
BRIDGE_THINGS = ["stone bridges", "public fountains", "clock towers"]
# kind -> [(statement, question, lo, hi)] ; {S0} subject at sentence start, {S} subject inside a question, {V} value
SIMPLE = {
    "number": [("{S0} keeps exactly {V} {th}.", "How many {th} does {S} keep?", 11, 98),
               ("{S0} paid {V} guineas for {ob}.", "How many guineas did {S} pay for {ob}?", 120, 480),
               ("{S0} employs {V} apprentices in the east wing.", "How many apprentices does {S} employ in the east wing?", 6, 60)],
    "text": [("{S0} marks every parcel with the sign '{V}'.", "Which sign does {S} mark every parcel with?", 0, 0),
             ("{S0} calls the family cutter '{V}'.", "What does {S} call the family cutter?", 0, 0),
             ("{S0} keeps the strongbox key under a stone carved with the word '{V}'.",
              "Which word is carved on the stone where {S} keeps the strongbox key?", 0, 0)],
    "date": [("{S0} took office on {V}.", "On what date did {S} take office?", 0, 0),
             ("{S0} signed the grain charter on {V}.", "On what date did {S} sign the grain charter?", 0, 0),
             ("{S0} opened the new schoolhouse on {V}.", "On what date did {S} open the new schoolhouse?", 0, 0)],
    "time": [("{S0} opens the market gate at {V}.", "At what time does {S} open the market gate?", 0, 0),
             ("{S0} rings the harbour bell at {V}.", "At what time does {S} ring the harbour bell?", 0, 0),
             ("{S0} unlocks the archive at {V}.", "At what time does {S} unlock the archive?", 0, 0)],
}


def wrap(d):
    d = d % 1.0
    return min(max(d, 0.01), 0.99)


def words_in(s):
    return len(s.split())


# ---------------------------------------------------------------------------------------------------- fact plan
class Plan:
    """Fact graph first: questions, gold answers and the invented sentences, with target depths in [0, 1]."""

    def __init__(self, master):
        self.master = master
        self.rq = Rng(derive(master, "questions"))
        self.ents = Ents(Rng(derive(master, "entities")))
        self.rp = Rng(derive(master, "placement"))
        self.questions, self.facts = [], []
        self._slot = 0
        bands = list(range(10))
        self.rp.shuffle(bands)
        self.bands = bands
        self._build()

    # -- helpers
    def anchor(self):
        band = self.bands[self._slot % 10]
        self._slot += 1
        return (band + 0.1 + 0.8 * self.rp.rand()) / 10.0, band

    def fact(self, q, role, sentence, depth):
        f = dict(id=f"F{len(self.facts) + 1:03d}", qkey=q["key"], role=role, sentence=sentence, depth_target=round(wrap(depth), 4))
        assert all(x["sentence"] != sentence for x in self.facts), sentence
        self.facts.append(f)
        q["evidence"].append(f["id"])
        return f

    def new_q(self, typ, kind, question, gold, accept=None, reject=None, **meta):
        q = dict(key=f"{typ}{len([x for x in self.questions if x['type'] == typ]) + 1}", type=typ, gold_kind=kind,
                 question=question, gold=gold, accept=accept if accept is not None else [], reject=reject or [], evidence=[])
        q.update(meta)
        self.questions.append(q)
        return q

    def value(self, kind, r, lo=0, hi=0, avoid=()):
        if kind == "number":
            return new_number(r, lo, hi, avoid)
        if kind == "text":
            return self.ents.word()
        if kind == "date":
            return new_date(r, avoid)
        return new_time(r, avoid)

    def vtext(self, kind, v, r):
        if kind == "date":
            return render_date(v, r.below(3))
        if kind == "time":
            return render_time(v, r.below(3))
        return str(v)

    def subject(self, pair=False):
        r, e = self.rq, self.ents
        if r.below(2) == 0:
            role = r.choice(ROLES)
            if pair:
                a, b = e.place_pair()
                return f"the {role} of {a}", f"the {role} of {b}"
            return f"the {role} of {e.place()}"
        title, given = r.choice(TITLES), r.choice(GIVEN)
        if pair:
            a, b = e.surname_pair()
            return f"{title} {given} {a}", f"{title} {given} {b}"
        return f"{title} {given} {e.surname()}"

    def _fill(self, tpl, S, V, ex):
        st, qu = tpl[0], tpl[1]
        return (st.format(S0=cap(S), V=V, **ex), qu.format(S=S, **ex))

    def gold_fields(self, kind, v):
        return (v, [v] if kind == "text" else [])

    # -- builders
    def _build(self):
        r = self.rq
        kinds4 = lambda: r.shuffle(["number", "text", "date", "time"])
        for kind in kinds4():
            self._direct(kind)
        for kind in kinds4():
            self._distractor(kind)
        for kind, mode in r.shuffle([("number", "dated"), ("text", "versioned"), ("date", "versioned"), ("time", "dated")]):
            self._update(kind, mode)
        for chain in r.shuffle([0, 1, 2, 3]):
            self._hop(chain)
        for n in r.shuffle([3, 4, 5, 6]):
            self._count(n)
        for i in r.shuffle([0, 1, 2, 3]):
            self._absent(i)
        # question order is shuffled so the id never leaks the type; ids Q01..Q24
        order = Rng(derive(self.master, "ordering"))
        order.shuffle(self.questions)
        for i, q in enumerate(self.questions, 1):
            q["id"] = f"Q{i:02d}"
        for f in self.facts:
            f["qid"] = next(q["id"] for q in self.questions if q["key"] == f["qkey"])
        order.shuffle(self.facts)          # fact order is irrelevant to the text; keep ids stable
        self.facts.sort(key=lambda f: f["id"])

    def _simple_parts(self, kind):
        r = self.rq
        tpl = r.choice(SIMPLE[kind])
        ex = dict(th=r.choice(THINGS), ob=r.choice(OBJECTS))
        return tpl, ex

    def _direct(self, kind):
        r = self.rq
        tpl, ex = self._simple_parts(kind)
        S = self.subject()
        v = self.value(kind, r, tpl[2], tpl[3])
        st, qu = self._fill(tpl, S, self.vtext(kind, v, r), ex)
        gold, accept = self.gold_fields(kind, v)
        q = self.new_q("direct", kind, qu, gold, accept)
        d, _ = self.anchor()
        self.fact(q, "answer", st, d)

    def _distractor(self, kind):
        r = self.rq
        tpl, ex = self._simple_parts(kind)
        S1, S2 = self.subject(pair=True)
        v1 = self.value(kind, r, tpl[2], tpl[3])
        v2 = self.value(kind, r, tpl[2], tpl[3], avoid=[v1] if kind != "text" else ())
        while kind == "text" and v2 == v1:
            v2 = self.value(kind, r, 0, 0)
        asked_first = r.below(2) == 0
        S, v, Sd, vd = (S1, v1, S2, v2) if asked_first else (S2, v2, S1, v1)
        st, qu = self._fill(tpl, S, self.vtext(kind, v, r), ex)
        std, _ = self._fill(tpl, Sd, self.vtext(kind, vd, r), ex)
        gold, accept = self.gold_fields(kind, v)
        q = self.new_q("distractor", kind, qu, gold, accept, reject=[vd])
        d, _ = self.anchor()
        self.fact(q, "answer", st, d)
        self.fact(q, "decoy", std, d + COMPANION_OFFSET if d < 0.6 else d - COMPANION_OFFSET)

    def _update(self, kind, mode):
        r, e = self.rq, self.ents
        P = e.place()
        if kind == "number":
            old, new = new_number(r, 8, 45), None
            new = new_number(r, 8, 45, avoid=[old])
            base = ("the weekly rent of the mill at {P} is {X} shillings", "the weekly rent of the mill at {P} is raised to {X} shillings")
            qu = f"According to the latest update, what is the weekly rent of the mill at {P}, in shillings?"
            ot, nt = str(old), str(new)
        elif kind == "text":
            old, new = e.word(), e.word()
            base = ("the password to the {P} cellar is '{X}'", "the password to the {P} cellar is changed to '{X}'")
            qu = f"According to the latest update, what is the password to the {P} cellar?"
            ot, nt = old, new
        elif kind == "date":
            old = new_date(r)
            new = new_date(r, avoid=[old])
            base = ("the {P} lantern fair is held on {X}", "the {P} lantern fair is moved to {X}")
            qu = f"According to the latest update, on what date is the {P} lantern fair held?"
            ot, nt = render_date(old, r.below(3)), render_date(new, r.below(3))
        else:
            old = new_time(r)
            new = new_time(r, avoid=[old])
            base = ("the ferry at {P} leaves at {X}", "the ferry at {P} now leaves at {X}")
            qu = f"According to the latest update, at what time does the ferry at {P} leave?"
            ot, nt = render_time(old, r.below(3)), render_time(new, r.below(3))
        if mode == "dated":
            ya = r.randint(1700, 1900)
            yb = ya + r.randint(3, 40)
            pa = f"From {MONTHS[r.below(12)]} {ya}"
            pb = f"From {MONTHS[r.below(12)]} {yb}"
        else:
            ra = r.randint(1, 4)
            rb = ra + r.randint(2, 5)
            pa, pb = f"Under revision {ra} of the {P} schedule", f"Under revision {rb} of the {P} schedule"
        so = f"{pa}, {base[0].format(P=P, X=ot)}."
        sn = f"{pb}, {base[1].format(P=P, X=nt)}."
        gold, accept = self.gold_fields(kind, new)
        q = self.new_q("update", kind, qu, gold, accept, reject=[old], update_mode=mode)
        d, _ = self.anchor()
        d_old = d + COMPANION_OFFSET if d < 0.6 else d - COMPANION_OFFSET
        self.fact(q, "latest", sn, d)
        self.fact(q, "superseded", so, d_old)

    def _hop(self, chain):
        r, e = self.rq, self.ents
        d, _ = self.anchor()
        ds = [wrap(d - 2 * COMPANION_OFFSET), wrap(d - COMPANION_OFFSET), d]
        if chain == 0:
            role, P, per, T, W = r.choice(ROLES), e.place(), e.person(), e.place(), e.word()
            sents = [f"The {role} of {P} is {per}.", f"{per} was born in the town of {T}.", f"{T} is famous for its {W} market."]
            qu, kind, gold = f"For what is the birthplace of the {role} of {P} famous?", "text", W
        elif chain == 1:
            P, p1, p2, W = e.place(), e.person(), e.person(), e.word()
            sents = [f"The only holder of the key to the {P} vault is {p1}.", f"{p1} is the younger sibling of {p2}.",
                     f"{p2} keeps a parrot called {cap(W)}."]
            qu, kind, gold = f"What is the name of the parrot kept by the elder sibling of the holder of the key to the {P} vault?", "text", W
        elif chain == 2:
            P, per, C = e.place(), e.person(), e.place()
            N, th = r.randint(7, 58), r.choice(BRIDGE_THINGS)
            sents = [f"The surgeon who serves the {P} barracks is Dr. {per}.", f"Dr. {per} trained in the city of {C}.",
                     f"The city of {C} has exactly {N} {th}."]
            qu, kind, gold = f"How many {th} does the city where the surgeon of the {P} barracks trained have?", "number", N
        else:
            P, H, per = e.place(), e.word(), e.person()
            iso = new_date(r)
            sents = [f"The best horse in the {P} stables is a bay stallion named {cap(H)}.",
                     f"{cap(H)} was bred by a farmer called {per}.", f"{per} was born on {render_date(iso, r.below(3))}."]
            qu, kind, gold = f"On what date was the breeder of the best horse in the {P} stables born?", "date", iso
        q = self.new_q("hop", kind, qu, gold, [gold] if kind == "text" else [], chain=chain)
        for i, (s, dd) in enumerate(zip(sents, ds)):
            self.fact(q, ("hop1", "hop2", "hop3")[i], s, dd)

    def _count(self, n):
        r, e = self.rq, self.ents
        sp, dec = e.species_pair()
        d, _ = self.anchor()
        nd = 2
        sites = r.sample(SITES, n + nd)
        # n target events evenly spread starting at the anchor depth, the decoy species at random depths
        q = self.new_q("count", "number", f"How many times is {article(sp).lower()} {sp} reported seen in the text? Answer with a number.", n,
                       reject=[nd, n + nd], species=sp, decoy_species=dec)
        for i in range(n):
            s = f"{article(sp)} {sp} was seen over the {sites[i]} by {r.choice(TITLES)} {e.surname()}."
            self.fact(q, "event", s, d + i / n)
        for j in range(nd):
            s = f"{article(dec)} {dec} was seen over the {sites[n + j]} by {r.choice(TITLES)} {e.surname()}."
            self.fact(q, "decoy_event", s, self.rp.rand())

    def _absent(self, i):
        r, e = self.rq, self.ents
        if i == 0:
            P = e.place()
            dec, qu, key, ent = f"The bell of the chapel at {P} is said to be very old.", f"In which year was the bell of the chapel at {P} cast?", ["cast"], P
        elif i == 1:
            P = e.place()
            dec, qu, key, ent = f"Many travellers admire the gardens of {P} Hall.", f"How many gardeners work at {P} Hall?", ["gardeners", "gardener"], P
        elif i == 2:
            S = self.subject()
            dec, qu, key, ent = f"{cap(S)} keeps a ledger in the east tower.", f"What is the name of the dog of {S}?", ["dog"], S
        else:
            per = e.titled()
            dec, qu, key, ent = (f"{per} paid {r.randint(120, 480)} guineas for the grey mare.",
                                 f"How many guineas did {per} pay for a carriage?", ["carriage"], per)
        q = self.new_q("absent", "unknown", qu, "unknown", [], absent_key=key, absent_entity=ent)
        d, _ = self.anchor()
        self.fact(q, "decoy", dec, d)


# ---------------------------------------------------------------------------------------------------- non-prose fillers (E)
CODE_NAMES = ["alpha", "bravo", "cobalt", "delta", "echo", "foxtrot", "gamma", "helix", "ion", "jade", "kappa", "lambda"]
GOODS = ["washers", "gaskets", "rivets", "bearings", "fuses", "relays", "sensors", "valves", "bolts", "springs"]
LOG_SVC = ["scheduler", "ingest", "gateway", "indexer", "billing", "cache", "auth", "mailer"]
LOG_MSG = ["job finished", "request served", "retrying connection", "cache refreshed", "queue drained",
           "checkpoint written", "token renewed", "batch committed"]


def gen_code(r):
    a, b, c = r.sample(CODE_NAMES, 3)
    k = r.randint(2, 9)
    fn = r.below(3)
    if fn == 0:
        return (f"def {a}_{b}(values, limit={k * 10}):\n    total = 0\n    for v in values:\n        if v > limit:\n"
                f"            continue\n        total += v * {k}\n    return total")
    if fn == 1:
        return (f"class {cap(a)}{cap(b)}:\n    def __init__(self, size={k * 8}):\n        self.size = size\n"
                f"        self.items = []\n\n    def push(self, item):\n        if len(self.items) >= self.size:\n"
                f"            self.items.pop(0)\n        self.items.append(item)")
    return (f"function {a}{cap(b)}(rows) {{\n  const out = [];\n  for (const row of rows) {{\n"
            f"    if (row.{c} % {k} === 0) out.push(row.{c} * {k});\n  }}\n  return out;\n}}")


def gen_table(r):
    rows = ["| item | batch | quantity | unit cost |", "|---|---|---|---|"]
    for _ in range(r.randint(5, 9)):
        rows.append(f"| {r.choice(GOODS)} | B{r.randint(100, 999)} | {r.randint(10, 999)} | {r.randint(1, 99)}.{r.randint(0, 99):02d} |")
    return "\n".join(rows)


def gen_log(r):
    lines = []
    h, m = r.randint(0, 22), r.randint(0, 59)
    for _ in range(r.randint(6, 12)):
        m += r.randint(0, 4)
        h, m = (h + m // 60) % 24, m % 60
        lines.append(f"2031-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}T{h:02d}:{m:02d}:{r.randint(0, 59):02d}Z "
                     f"{r.choice(['INFO', 'INFO', 'WARN', 'DEBUG'])} {r.choice(LOG_SVC)}: {r.choice(LOG_MSG)} "
                     f"id={r.randint(1000, 9999)} ms={r.randint(3, 900)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- assembly
def pick_prose(domain, budget, r, used):
    """Consecutive-paragraph runs from random articles of one domain, trimmed at a sentence to ~budget words."""
    arts = load_sources()[domain]
    pars, total, guard = [], 0, 0
    while total < budget:
        guard += 1
        if guard > 5000:
            raise RuntimeError(f"source pool of {domain} exhausted at {total}/{budget} words")
        ai = r.below(len(arts))
        title, plist = arts[ai]
        start = r.below(len(plist))
        run = r.randint(3, 8)
        for k in range(start, min(start + run, len(plist))):
            if (domain, ai, k) in used or total >= budget:
                break
            used.add((domain, ai, k))
            sents = split_sentences(plist[k])
            pars.append([(s, None) for s in sents])
            total += sum(words_in(s) for s in sents)
    while total > budget and (len(pars) > 1 or len(pars[0]) > 1):
        last = pars[-1]
        total -= words_in(last[-1][0])
        last.pop()
        if not last:
            pars.pop()
    return pars


def build_sections(plan, scenario, domains, target_words, seed):
    """-> list of sections; a section = list of paragraphs; a paragraph = {kind, sents:[(text, fact_id|None)]}."""
    rs = Rng(derive(seed, "sources"))
    rn = Rng(derive(seed, "nonprose"))
    fact_words = sum(words_in(f["sentence"]) for f in plan.facts)
    per_sec = max(1, (target_words - fact_words) // len(domains))
    used, sections = set(), []
    for dom in domains:
        prose_budget = int(per_sec * (0.55 if scenario == "E" else 1.0))
        paras = [dict(kind="prose", sents=s) for s in pick_prose(dom, prose_budget, rs, used)]
        if scenario == "E":
            extra, tot = [], 0
            while tot < per_sec - prose_budget:
                kind = rn.choice(["code", "table", "log"])
                txt = {"code": gen_code, "table": gen_table, "log": gen_log}[kind](rn)
                extra.append(dict(kind=kind, sents=[(txt, None)]))
                tot += words_in(txt)
            for p in extra:                       # random merge positions
                paras.insert(rn.below(len(paras) + 1), p)
        sections.append(paras)
    # plant facts: depth -> (section, paragraph, sentence slot)
    rp = Rng(derive(seed, "insertion"))
    n = len(sections)
    for f in sorted(plan.facts, key=lambda x: (x["depth_target"], x["id"])):
        d = f["depth_target"]
        si = min(int(d * n), n - 1)
        sec = sections[si]
        pi = min(int((d * n - si) * len(sec)), len(sec) - 1)
        while sec[pi]["kind"] != "prose":
            pi = (pi + 1) % len(sec)
        sents = sec[pi]["sents"]
        sents.insert(rp.below(len(sents) + 1), (f["sentence"], f["id"]))
    return sections


def render(sections, scenario, drop_facts=False):
    def ptxt(p):
        return " ".join(s for s, fid in p["sents"] if not (drop_facts and fid))
    if scenario in ("A", "B", "E"):
        pars = [ptxt(p) for sec in sections for p in sec]
    elif scenario == "C":
        pars, i = [], 0
        while any(i < len(sec) for sec in sections):
            pars += [ptxt(sec[i]) for sec in sections if i < len(sec)]
            i += 1
    elif scenario == "D":
        streams = [[s for p in sec for s, fid in p["sents"] if not (drop_facts and fid)] for sec in sections]
        flat, i = [], 0
        while any(i < len(st) for st in streams):
            flat += [st[i] for st in streams if i < len(st)]
            i += 1
        pars = [" ".join(flat[k:k + 5]) for k in range(0, len(flat), 5)]
    else:
        raise ValueError(scenario)
    return "\n\n".join(x for x in pars if x.strip())


def build_prompt(questions, text, instructions=INSTRUCTIONS):
    qtext = "\n".join(f"{q['id']}. {q['question']}" for q in questions)
    return (f"{instructions}\n\nQuestions:\n{qtext}\n\n--- TEXT START ---\n{text}\n--- TEXT END ---\n\n"
            f"Questions again:\n{qtext}\n")


def make_doc(seed, scenario, size, domain=None):
    if scenario not in SCENARIOS or size not in SIZES:
        raise ValueError((scenario, size))
    plan = Plan(seed)
    if scenario == "A":
        domain = domain or Rng(derive(seed, "domain")).choice(DOMAINS)
        domains = [domain]
    else:
        domains = Rng(derive(seed, "domain-order")).shuffle(list(DOMAINS))
    target = SIZES[size]
    sections = build_sections(plan, scenario, domains, target, seed)
    text = render(sections, scenario)
    removed = render(sections, scenario, drop_facts=True)
    L = len(text)
    facts = []
    for f in plan.facts:
        assert text.count(f["sentence"]) == 1, ("fact not exactly once", f)
        facts.append(dict(id=f["id"], qid=f["qid"], role=f["role"], sentence=f["sentence"],
                          depth_target=f["depth_target"], depth=round(text.find(f["sentence"]) / L, 4)))
    qs = []
    for q in plan.questions:
        o = dict(id=q["id"], type=q["type"], question=q["question"], gold=q["gold"], gold_kind=q["gold_kind"],
                 accept=q["accept"], reject=q["reject"], evidence=q["evidence"])
        for k in ("update_mode", "chain", "species", "decoy_species", "absent_key", "absent_entity"):
            if k in q:
                o[k] = q[k]
        qs.append(o)
    qs.sort(key=lambda q: q["id"])
    did = f"{scenario}-{size}-s{seed}" + (f"-{domain}" if scenario == "A" else "")
    return dict(
        doc_id=did, scenario=scenario, seed=seed, size_target=size, size_target_words=target, domain_order=domains,
        text=text,
        questions=qs,
        instructions=INSTRUCTIONS,
        controls=dict(question_only_prompt=build_prompt(qs, "(no text is provided)"), evidence_removed_text=removed),
        facts=facts,
        stats=dict(words=words_in(text), chars=L, est_tokens_chars_div_4=L // 4,
                   evidence_removed_words=words_in(removed), fact_words=sum(words_in(f["sentence"]) for f in facts),
                   fact_depth_histogram=[sum(1 for f in facts if min(int(f["depth"] * 10), 9) == b) for b in range(10)]),
        generator=dict(version=GEN_VERSION, prng="splitmix64", source_manifest_sha256=sha_file(
            os.path.join(HERE, "sources", "MANIFEST.json"))),
    )


def sha_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def dump(doc):
    return json.dumps(doc, ensure_ascii=False, indent=1) + "\n"


PILOT = ([("B", "8k", s, None) for s in (101, 102, 103, 104)]
         + [(sc, "8k", s, None) for s in (201, 202) for sc in ("A", "D")]
         + [("B", "2k", 301, None)])


TIER1_SEEDS = (1001, 1002, 1003, 1004, 1005, 1006)
TIER1_SIZES = ("8k", "16k", "32k")
TIER1 = [(sc, size, seed, None) for seed in TIER1_SEEDS for size in TIER1_SIZES for sc in SCENARIOS]   # A picks its domain by seed


def write_manifest(outdir):
    files = sorted(f for f in os.listdir(outdir) if f.endswith(".json") and f != "MANIFEST.json")
    man = dict(generator=GEN_VERSION,
               code_sha256=dict(gen=sha_file(os.path.join(HERE, "gen.py")), score=sha_file(os.path.join(HERE, "score.py"))),
               sources_manifest_sha256=sha_file(os.path.join(HERE, "sources", "MANIFEST.json")),
               files={f: sha_file(os.path.join(outdir, f)) for f in files})
    with open(os.path.join(outdir, "MANIFEST.json"), "w") as fh:
        fh.write(json.dumps(man, indent=1) + "\n")
    return man


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pilot")
    sub.add_parser("tier1")
    one = sub.add_parser("one")
    one.add_argument("--scenario", required=True)
    one.add_argument("--size", required=True)
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--domain")
    one.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args(argv)
    if a.cmd in ("pilot", "tier1"):
        out = os.path.join(HERE, "out")
        os.makedirs(out, exist_ok=True)
        for sc, size, seed, dom in (PILOT if a.cmd == "pilot" else TIER1):
            d = make_doc(seed, sc, size, dom)
            with open(os.path.join(out, d["doc_id"] + ".json"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(dump(d))
            print(d["doc_id"], d["stats"]["words"], "words", d["stats"]["chars"], "chars", d["domain_order"][:1])
        write_manifest(out)
    else:
        os.makedirs(a.out, exist_ok=True)
        d = make_doc(a.seed, a.scenario, a.size, a.domain)
        with open(os.path.join(a.out, d["doc_id"] + ".json"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(dump(d))
        print(d["doc_id"])


if __name__ == "__main__":
    sys.exit(main())
