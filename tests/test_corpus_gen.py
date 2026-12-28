"""Generator tests: determinism, fact placement, ground truth, controls, licence/attribution files."""
import hashlib, json, os, re
from collections import Counter

import pytest

from corpus import gen

OUT = os.path.join(os.path.dirname(gen.__file__), "out")
SEEDS = [101, 102, 103, 104, 201, 202, 301, 7, 99]


@pytest.fixture(scope="module")
def docs():
    return {(sc, s): gen.make_doc(s, sc, "8k") for s in SEEDS[:4] for sc in "ABCDE"}


def source_text_lower():
    man = json.load(open(os.path.join(gen.HERE, "sources", "MANIFEST.json"), encoding="utf-8"))
    return "\n".join(open(os.path.join(gen.HERE, m["file"]), encoding="utf-8").read().lower() for m in man)


# ------------------------------------------------------------------ determinism
def test_same_seed_is_byte_identical():
    a = gen.dump(gen.make_doc(101, "B", "8k"))
    b = gen.dump(gen.make_doc(101, "B", "8k"))
    assert a == b
    assert gen.dump(gen.make_doc(102, "B", "8k")) != a


def test_prng_reference_values():
    r = gen.Rng(0)
    assert [r.u64() for _ in range(2)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4]   # published SplitMix64 vectors


def test_pilot_files_match_a_fresh_generation_and_manifest():
    man = json.load(open(os.path.join(OUT, "MANIFEST.json")))
    assert man["generator"] == gen.GEN_VERSION
    names = sorted(f for f in os.listdir(OUT) if f.endswith(".json") and f != "MANIFEST.json")
    assert names == sorted(man["files"]) and len(names) == len(gen.PILOT) + len(gen.TIER1)
    for sc, size, seed, dom in gen.PILOT + gen.TIER1:
        d = gen.make_doc(seed, sc, size, dom)
        raw = open(os.path.join(OUT, d["doc_id"] + ".json"), encoding="utf-8").read()
        assert raw == gen.dump(d), d["doc_id"]
        assert hashlib.sha256(raw.encode()).hexdigest() == man["files"][d["doc_id"] + ".json"]
    for key, fn in (("gen", "gen.py"), ("score", "score.py")):
        assert man["code_sha256"][key] == gen.sha_file(os.path.join(gen.HERE, fn)), "regenerate out/ after editing code"
    assert man["sources_manifest_sha256"] == gen.sha_file(os.path.join(gen.HERE, "sources", "MANIFEST.json"))


def test_sources_hashes_and_attribution():
    man = json.load(open(os.path.join(gen.HERE, "sources", "MANIFEST.json"), encoding="utf-8"))
    attrib = open(os.path.join(gen.HERE, "ATTRIBUTION.md"), encoding="utf-8").read()
    assert {m["domain"] for m in man} == set(gen.DOMAINS)
    for d in gen.DOMAINS:
        assert sum(1 for m in man if m["domain"] == d) >= 6
    for m in man:
        assert hashlib.sha256(open(os.path.join(gen.HERE, m["file"]), "rb").read()).hexdigest() == m["sha256"]
        assert str(m["revid"]) in attrib and m["url"] in attrib and "CC BY-SA 4.0" in attrib


# ------------------------------------------------------------------ structure and balance
def test_24_questions_four_per_type_and_kinds(docs):
    for d in docs.values():
        qs = d["questions"]
        assert [q["id"] for q in qs] == [f"Q{i:02d}" for i in range(1, 25)]
        assert Counter(q["type"] for q in qs) == {t: 4 for t in gen.TYPES}
        assert {q["gold_kind"] for q in qs} <= {"number", "text", "date", "time", "unknown"}
        for t in ("direct", "distractor", "update"):
            assert sorted(q["gold_kind"] for q in qs if q["type"] == t) == ["date", "number", "text", "time"]
        assert all(q["gold_kind"] == "unknown" and q["gold"] == "unknown" for q in qs if q["type"] == "absent")
        assert sorted(q["gold"] for q in qs if q["type"] == "count") == [3, 4, 5, 6]


def test_same_seed_same_facts_in_every_scenario(docs):
    for s in SEEDS[:4]:
        base = docs[("B", s)]
        for sc in "ACDE":
            o = docs[(sc, s)]
            assert o["questions"] == base["questions"]
            assert [f["sentence"] for f in o["facts"]] == [f["sentence"] for f in base["facts"]]


def test_depth_bands_are_spread_and_distances_fixed(docs):
    for s in SEEDS[:4]:
        d = docs[("B", s)]
        anchors = [f for f in d["facts"] if f["role"] in ("answer", "latest", "hop3")] + \
                  [f for f in d["facts"] if f["role"] == "decoy" and next(q for q in d["questions"] if q["id"] == f["qid"])["type"] == "absent"]
        bands = Counter(int(f["depth_target"] * 10) for f in anchors)
        assert set(bands) == set(range(10)) and max(bands.values()) <= 3 and min(bands.values()) >= 1
        for q in d["questions"]:
            if q["type"] in ("distractor", "update"):
                ev = {f["role"]: f for f in d["facts"] if f["qid"] == q["id"]}
                a = ev["answer" if q["type"] == "distractor" else "latest"]
                b = ev["decoy" if q["type"] == "distractor" else "superseded"]
                assert abs(abs(a["depth_target"] - b["depth_target"]) - gen.COMPANION_OFFSET) < 1e-3
        # the real depth in the text follows the target (B/A keep order; tolerance for section rounding)
        assert all(abs(f["depth"] - f["depth_target"]) < 0.06 for f in d["facts"])


@pytest.mark.parametrize("size", ["2k", "8k", "16k", "32k"])
def test_sizes(size):
    d = gen.make_doc(5, "B", size)
    assert abs(d["stats"]["words"] / gen.SIZES[size] - 1) < 0.06
    assert d["stats"]["chars"] == len(d["text"])
    assert d["size_target"] == size


@pytest.mark.parametrize("domain", gen.DOMAINS)
def test_scenario_a_32k_is_possible_for_every_domain(domain):
    d = gen.make_doc(5, "A", "32k", domain)
    assert d["domain_order"] == [domain] and abs(d["stats"]["words"] / gen.SIZES["32k"] - 1) < 0.06


def test_b_c_d_use_the_same_content_and_e_has_non_prose(docs):
    for s in SEEDS[:4]:
        tokens = {sc: Counter(docs[(sc, s)]["text"].split()) for sc in "BCD"}
        assert tokens["B"] == tokens["C"] == tokens["D"]
        assert docs[("B", s)]["text"] != docs[("C", s)]["text"] != docs[("D", s)]["text"]
        e = docs[("E", s)]["text"]
        assert "|---|" in e and "def " in e or "function " in e or "class " in e
        assert re.search(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", e)
        assert docs[("A", s)]["domain_order"] and len(docs[("A", s)]["domain_order"]) == 1
        assert sorted(docs[("B", s)]["domain_order"]) == sorted(gen.DOMAINS)


# ------------------------------------------------------------------ ground truth
def test_every_fact_exactly_once_and_gold_in_its_fact(docs):
    for d in docs.values():
        for f in d["facts"]:
            assert d["text"].count(f["sentence"]) == 1, f
        by_q = {}
        for f in d["facts"]:
            by_q.setdefault(f["qid"], []).append(f)
        for q in d["questions"]:
            ev = by_q[q["id"]]
            assert [f["id"] for f in ev] == q["evidence"] or sorted(f["id"] for f in ev) == sorted(q["evidence"])
            if q["type"] == "direct" and q["gold_kind"] == "text":
                assert len(ev) == 1 and q["gold"] in ev[0]["sentence"]
            if q["type"] in ("distractor", "update") and q["gold_kind"] == "text":
                ans = next(f for f in ev if f["role"] in ("answer", "latest"))
                assert q["gold"] in ans["sentence"] and all(r not in ans["sentence"] for r in q["reject"])
                other = next(f for f in ev if f["role"] in ("decoy", "superseded"))
                assert q["reject"][0] in other["sentence"]


def test_counting_gold_equals_actual_count_and_decoy_species_present(docs):
    for d in docs.values():
        for q in (q for q in d["questions"] if q["type"] == "count"):
            assert len(re.findall(rf"\b{q['species']}\b", d["text"])) == q["gold"]
            assert len(re.findall(rf"\b{q['decoy_species']}\b", d["text"])) == 2
            assert q["species"][:-3] != "" and q["species"] != q["decoy_species"]
            assert q["reject"] == [2, q["gold"] + 2]


def test_decoys_old_values_and_hop_links_present(docs):
    for d in docs.values():
        roles = Counter((next(q for q in d["questions"] if q["id"] == f["qid"])["type"], f["role"]) for f in d["facts"])
        assert roles[("distractor", "decoy")] == 4 and roles[("update", "superseded")] == 4
        assert roles[("hop", "hop1")] == roles[("hop", "hop2")] == roles[("hop", "hop3")] == 4
        assert roles[("absent", "decoy")] == 4
        for q in d["questions"]:
            if q["type"] == "update":     # explicit dates or revision numbers, so the latest is decidable in any order
                s = {f["role"]: f["sentence"] for f in d["facts"] if f["qid"] == q["id"]}
                if q["update_mode"] == "versioned":
                    ra, rb = (int(re.search(r"revision (\d+)", s[k]).group(1)) for k in ("superseded", "latest"))
                    assert rb > ra
                else:
                    ya, yb = (int(re.search(r"From \w+ (\d{4})", s[k]).group(1)) for k in ("superseded", "latest"))
                    assert yb > ya


def test_absent_questions_are_really_unanswerable(docs):
    for d in docs.values():
        for q in (q for q in d["questions"] if q["type"] == "absent"):
            ent = q["absent_entity"]
            assert d["text"].lower().count(ent.lower()) == 1                       # only the decoy sentence names it
            sent = next(f["sentence"] for f in d["facts"] if f["qid"] == q["id"])
            assert ent.lower() in sent.lower() and not any(k in sent.lower() for k in q["absent_key"])


def test_fictional_names_never_occur_in_the_sources():
    src = source_text_lower()
    words = set(re.findall(r"[a-z]+", src))
    for seed in list(range(1, 41)) + SEEDS:
        plan = gen.Plan(seed)
        assert plan.ents.used
        assert not (plan.ents.used & words), (seed, plan.ents.used & words)
        for t in plan.ents.used:
            assert t not in src
        for f in plan.facts:     # the full person names (given name + invented surname) are absent as strings too
            for m in re.findall(rf"\b(?:{'|'.join(gen.GIVEN)}) [A-Z][a-z]+", f["sentence"]):
                assert m.lower() not in src


def test_invented_tokens_live_only_in_fact_sentences(docs):
    for d in docs.values():
        used = gen.Plan(d["seed"]).ents.used
        stripped = d["controls"]["evidence_removed_text"].lower()
        words = set(re.findall(r"[a-z]+", stripped))
        assert not (used & words)
        assert any(t in d["text"].lower() for t in used)


def test_controls(docs):
    for d in docs.values():
        c = d["controls"]
        assert not any(f["sentence"] in c["evidence_removed_text"] for f in d["facts"])
        assert len(c["evidence_removed_text"].split()) == d["stats"]["evidence_removed_words"] < len(d["text"].split())
        assert "(no text is provided)" in c["question_only_prompt"]
        assert d["text"][:200] not in c["question_only_prompt"]
        assert all(q["id"] in c["question_only_prompt"] for q in d["questions"])
        assert d["instructions"] == gen.INSTRUCTIONS and "unknown" in d["instructions"] and "JSON" in d["instructions"]
        assert gen.build_prompt(d["questions"], d["text"]).count(d["text"]) == 1


def test_tier1_set_is_complete_paired_and_domain_by_seed():
    assert len(gen.TIER1) == 6 * 5 * 3 and {t[2] for t in gen.TIER1} == set(range(1001, 1007))
    ids = {gen.make_doc(1003, sc, "8k")["doc_id"] for sc in gen.SCENARIOS}
    assert len(ids) == 5
    a, a16 = gen.make_doc(1003, "A", "8k"), gen.make_doc(1003, "A", "16k")
    assert a["domain_order"] == a16["domain_order"]                       # A's domain depends on the seed only
    assert [q["gold"] for q in a["questions"]] == [q["gold"] for q in gen.make_doc(1003, "A", "8k")["questions"]]
    assert gen.make_doc(1003, "B", "32k")["stats"]["est_tokens_chars_div_4"] > 30000
