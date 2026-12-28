"""Download and clean the source articles (English Wikipedia, CC BY-SA 4.0) for the long-context corpus.

Run once; the cleaned texts and the provenance are committed (sources/, ATTRIBUTION.md), so the benchmark does not
depend on the network afterwards.  Usage: python3 corpus/fetch_sources.py
"""
import hashlib, json, os, re, sys, time, urllib.parse, urllib.request
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://en.wikipedia.org/w/api.php"
UA = "longctx-benchmark-corpus/0.1 (open research kit; plain-text extracts, polite rate)"
KEEP_PER_DOMAIN = 6

CANDIDATES = {
    "history": ["French_Revolution", "Industrial_Revolution", "Byzantine_Empire", "Ming_dynasty", "Ottoman_Empire",
                "Mongol_Empire", "Roman_Empire", "Age_of_Discovery"],
    "law": ["Common_law", "Contract", "Tort", "Constitutional_law", "International_law", "Criminal_law",
            "Magna_Carta", "Copyright"],
    "medicine": ["Immune_system", "Cancer", "Malaria", "Tuberculosis", "Diabetes", "Evolution", "Photosynthesis",
                 "Human_brain"],
    "economics": ["Inflation", "Keynesian_economics", "Central_bank", "International_trade", "Great_Depression",
                  "Monetary_policy", "Capitalism", "Financial_crisis_of_2007%E2%80%932008"],
    "mathematics": ["Calculus", "Prime_number", "Graph_theory", "Number_theory", "Group_theory", "Statistics",
                    "Probability_theory", "Linear_algebra"],
    "engineering": ["Electrical_engineering", "Mechanical_engineering", "Civil_engineering", "Aerospace_engineering",
                    "Steam_engine", "Systems_engineering", "Materials_science", "Nuclear_reactor"],
    "software": ["Operating_system", "Software_engineering", "Database", "Computer_network", "Compiler",
                 "Software_testing", "Computer_security", "Version_control"],
    "geography": ["Climate_change", "Amazon_rainforest", "Sahara", "Himalayas", "Great_Barrier_Reef", "Arctic",
                  "Nile", "Ocean"],
}
DROP_SECTIONS = {"references", "see also", "external links", "notes", "further reading", "bibliography", "sources",
                 "citations", "footnotes", "works cited", "general bibliography", "notes and references", "gallery",
                 "references and notes", "explanatory notes", "other reading", "online sources", "primary sources"}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # network hiccup: back off and retry
            time.sleep(8 * (attempt + 1))
            err = e
    raise err


def clean(extract):
    out, skip = [], False
    for line in extract.split("\n"):
        m = re.match(r"^(=+)\s*(.*?)\s*\1\s*$", line)
        if m:
            skip = m.group(2).lower() in DROP_SECTIONS
            continue
        line = line.strip()
        if skip or not line:
            continue
        if "displaystyle" in line or "\\(" in line or re.search(r"[{}\\]", line):
            continue
        line = re.sub(r"[\u2060\u200b\u00ad]", "", line)
        line = re.sub(r"\s+", " ", line)
        if len(line.split()) < 25:       # headings remnants, list items, captions
            continue
        out.append(line)
    return "\n\n".join(out)


def main():
    today = date.today().isoformat()
    meta = []
    for domain, titles in CANDIDATES.items():
        got = []
        for t in titles:
            q = urllib.parse.urlencode({"action": "query", "prop": "extracts|revisions", "explaintext": 1,
                                        "rvprop": "ids", "titles": urllib.parse.unquote(t), "redirects": 1,
                                        "format": "json", "formatversion": 2})
            page = get(f"{API}?{q}")["query"]["pages"][0]
            text = clean(page["extract"])
            got.append(dict(domain=domain, title=page["title"], pageid=page["pageid"],
                            revid=page["revisions"][0]["revid"],
                            url="https://en.wikipedia.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_")),
                            retrieved=today, words=len(text.split()), text=text))
            time.sleep(3)
        got.sort(key=lambda g: -g["words"])
        os.makedirs(f"{HERE}/sources/{domain}", exist_ok=True)
        for g in got[:KEEP_PER_DOMAIN]:
            fn = re.sub(r"[^a-z0-9]+", "_", g["title"].lower()).strip("_") + ".txt"
            with open(f"{HERE}/sources/{domain}/{fn}", "w", encoding="utf-8", newline="\n") as f:
                f.write(g.pop("text") + "\n")
            g["file"] = f"sources/{domain}/{fn}"
            g["sha256"] = hashlib.sha256(open(f"{HERE}/{g['file']}", "rb").read()).hexdigest()
            meta.append(g)
    json.dump(meta, open(f"{HERE}/sources/MANIFEST.json", "w"), indent=1, ensure_ascii=False)
    lines = ["# Attribution of the source texts", "",
             "All source texts are plain-text extracts of English Wikipedia articles, licensed under "
             "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each file was cleaned (references, "
             "headings, lists, tables, formula remnants removed) and is redistributed under the same licence. Authors: "
             "see the history page of each article. The generated documents in `out/` embed passages of these "
             "texts and are therefore also CC BY-SA 4.0; the code (`gen.py`, `score.py`, `fetch_sources.py`) is MIT.", "",
             "| Domain | Article | Page id | Revision id | Retrieved | Words | Licence |", "|---|---|---|---|---|---|---|"]
    for g in meta:
        lines.append(f"| {g['domain']} | [{g['title']}]({g['url']}) (history: {g['url']}?action=history) | {g['pageid']} | "
                     f"{g['revid']} | {g['retrieved']} | {g['words']} | CC BY-SA 4.0 |")
    open(f"{HERE}/ATTRIBUTION.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    for g in meta:
        print(g["domain"], g["title"], g["revid"], g["words"])


if __name__ == "__main__":
    sys.exit(main())
