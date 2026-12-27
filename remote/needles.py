"""Invented facts ("needles") hidden at known depths of a long public-domain text, with questions and gold answers.
English only (POC rule). The facts are invented, so a model cannot answer them from memory: it must read the context.
N1-N8: single facts at 5..95 % depth.  M1-M2: multi-hop, each needs two facts placed far apart."""
import json, re

FACTS = [
    # (id, depth, sentence, question, gold)
    ("N1", 0.05, "The harbour master of Velmoor keeps exactly 47 brass lanterns in the east tower.",
     "How many brass lanterns does the harbour master of Velmoor keep in the east tower?", "47"),
    ("N2", 0.18, "Captain Idris Fenwold always signs his letters with green ink made from crushed juniper.",
     "From what is Captain Idris Fenwold's green ink made?", "juniper"),
    ("N3", 0.30, "The secret password to the Ashgrove library cellar is 'copperfinch'.",
     "What is the password to the Ashgrove library cellar?", "copperfinch"),
    ("N4", 0.42, "Mrs. Thalia Brennick paid 312 guineas for the grey mare named Solstice.",
     "How many guineas did Mrs. Thalia Brennick pay for the mare Solstice?", "312"),
    ("N5", 0.55, "The old bridge at Dunmere was rebuilt in the year 1784 after the great flood.",
     "In which year was the old bridge at Dunmere rebuilt?", "1784"),
    ("N6", 0.67, "Lord Casimir Oakhaven's favourite dish is roasted quince with clove honey.",
     "What is Lord Casimir Oakhaven's favourite dish?", "quince"),
    ("N7", 0.80, "The music box in the blue parlour plays a waltz composed by a man called Ezra Vantill.",
     "Who composed the waltz played by the music box in the blue parlour?", "Vantill"),
    ("N8", 0.95, "The village of Harrowby holds its lantern fair on the ninth of October every year.",
     "On what date does the village of Harrowby hold its lantern fair?", "ninth of October"),
    # multi-hop: A at low depth, B at high depth
    ("M1a", 0.10, "The keeper of the north lighthouse is a woman named Orla Penhallow.", None, None),
    ("M1b", 0.88, "Orla Penhallow was born in the small town of Kessbridge.", None, None),
    ("M2a", 0.25, "The only person who holds a key to the Ravensworth vault is Mr. Augustin Dree.", None, None),
    ("M2b", 0.72, "Mr. Augustin Dree is allergic to saffron.", None, None),
]
MULTI = [("M1", "In which town was the keeper of the north lighthouse born?", "Kessbridge"),
         ("M2", "What is the person who holds the key to the Ravensworth vault allergic to?", "saffron")]


def questions():
    qs = [(f[0], f[3], f[4]) for f in FACTS if f[3]] + MULTI
    return qs


def insert(text: str) -> str:
    """Insert each fact at its depth, at a paragraph or sentence boundary, so the prose stays readable."""
    out = text
    for _, depth, sentence, _, _ in sorted(FACTS, key=lambda f: -f[1]):
        pos = int(len(out) * depth)
        cut = out.find("\n\n", pos)
        if cut == -1 or cut - pos > 3000:
            cut = out.find(". ", pos) + 1 or pos
        out = out[:cut] + " " + sentence + out[cut:]
    return out


def task(text_with_facts: str) -> str:
    qs = questions()
    qtext = "\n".join(f'{i}. ({q[0]}) {q[1]}' for i, q in enumerate(qs, 1))
    return ("Read the text below carefully. Then do two things.\n"
            "FIRST, answer the questions using ONLY the text, as one line of JSON mapping each question id to a short answer, "
            'for example {"N1": "...", "M1": "..."}. Write "unknown" if the text does not say.\n'
            "SECOND, write a summary of the text of about 250 words.\n\n"
            f"Questions:\n{qtext}\n\n--- TEXT START ---\n{text_with_facts}\n--- TEXT END ---\n\n"
            f"Questions again:\n{qtext}\n")


def score(answer: str) -> dict:
    """Deterministic score: the gold token must appear (case-insensitive) in the model's answer for that id."""
    m = re.search(r"\{[^{}]*\}", answer or "", re.S)
    try:
        got = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        got = {}
    res = {}
    for qid, _, gold in questions():
        res[qid] = gold.lower() in str(got.get(qid, "")).lower()
    single = [k for k in res if k.startswith("N")]; multi = [k for k in res if k.startswith("M")]
    return dict(json_ok=bool(got), correct=sum(res.values()), total=len(res),
                single=f"{sum(res[k] for k in single)}/{len(single)}", multihop=f"{sum(res[k] for k in multi)}/{len(multi)}",
                per_question=res)
