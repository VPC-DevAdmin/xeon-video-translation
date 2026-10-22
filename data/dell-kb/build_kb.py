"""Merge the researched Dell fact files into the knowledge base AI Seamus answers from.

    python data/dell-kb/build_kb.py            # writes kb.json here; deploy to /jobs/knowledge/dell/

Each area file (servers, storage, client, ai-company) was researched from dell.com, the
Dell newsroom and investor pages, with secondary press, and every item carries its
sources. Items without a name, summary or source are dropped; duplicate ids keep the
first; strings are trimmed to what a voice assistant would say."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
AREAS = ("servers", "storage", "client", "ai-company")


def clean(text, limit):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def main() -> int:
    items, seen, dropped, researched = [], set(), [], []
    for area in AREAS:
        path = HERE / f"{area}.json"
        if not path.exists():
            print(f"missing {path.name}", file=sys.stderr)
            continue
        data = json.loads(path.read_text())
        researched.append(data.get("researched", ""))
        for raw in data.get("items", []):
            name, summary, sources = raw.get("name"), raw.get("summary"), raw.get("sources") or []
            ident = re.sub(r"[^a-z0-9]+", "-", str(raw.get("id") or name or "").lower()).strip("-")
            if not (name and summary and sources and ident) or ident in seen:
                dropped.append(name or ident)
                continue
            seen.add(ident)
            items.append({
                "id": ident, "area": data.get("area", area), "name": clean(name, 80),
                "family": clean(raw.get("family"), 60), "kind": clean(raw.get("kind"), 80),
                "announced": raw.get("announced"), "status": raw.get("status") or "current",
                "summary": clean(summary, 420),
                "specs": {clean(k, 30): clean(v, 140) for k, v in (raw.get("specs") or {}).items() if v},
                "use_cases": [clean(u, 60) for u in (raw.get("use_cases") or [])][:5],
                "keywords": sorted({clean(k, 40).lower() for k in (raw.get("keywords") or []) if k})[:15],
                "sources": [s for s in sources if str(s).startswith("http")][:4]})
    kb = {"company": "Dell Technologies", "researched": max(researched) if researched else None,
          "notice": "Product facts researched from public Dell sources; check dell.com for current configurations and pricing.",
          "items": items}
    (HERE / "kb.json").write_text(json.dumps(kb, indent=1, ensure_ascii=False))
    print(f"{len(items)} items from {len(researched)} areas; dropped {len(dropped)}: {dropped[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
