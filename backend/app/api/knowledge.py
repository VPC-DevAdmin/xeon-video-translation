"""What a persona knows about its company's products and services: a researched,
sourced fact base (data/dell-kb/build_kb.py builds Dell's) for grounded answers.

A knowledge base lives at JOB_ARTIFACTS_DIR/knowledge/<id>/kb.json and a persona opts in
with a "knowledge" field. Every turn the model sees a compact index of every item (one
line each, identical every turn so the LLM server keeps it cached) and then the full
facts of the items most relevant to the question (summary, specs, use cases). It may
only state facts given there."""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from ..config import settings
from .store import _tokens

DETAIL_ITEMS = 7
STATUS_WEIGHT = {"current": 1.0, "announced": 0.9, "previous": 0.6}
NEWEST = re.compile(r"\b(newest|latest|new|current|recent|last|this year|upcoming|next)\b", re.I)
# Words people use for what the facts call something else.
SYNONYMS = {"quarter": "quarter quarterly earnings results", "quarterly": "quarter quarterly earnings results",
            "earnings": "earnings results revenue quarterly", "financials": "earnings results revenue",
            "laptop": "laptop notebook", "notebook": "laptop notebook", "backup": "backup data protection",
            "gpu": "gpu gpus accelerator", "gpus": "gpu gpus accelerator", "nas": "file storage scale-out",
            "switch": "switch networking", "warranty": "warranty prosupport support"}
# Short facts asked often enough to keep in front of the model every turn (cached with
# the index): who the company is and who runs it.
PINNED = ("dell-company-overview", "dell-leadership")
INDEX_SPECS = ("gpus", "processors", "processor", "capacity", "revenue")

RULES = (
    "Answer only from the facts above. Never invent specifications, model numbers, prices, dates, "
    "benchmarks or customer names; if a detail is not listed, say you do not have that detail to hand "
    "and suggest dell.com or a Dell account team. Prefer current-generation products, and say when "
    "something is a previous generation. Name products the way people say them (the PowerEdge "
    "XE9680, PowerStore), at most two or three per answer, and keep specs to the one or two that "
    "answer the question. Asked for the newest or latest, go by the dates above and say whether it is "
    "shipping or only announced. Do not read source links aloud.")


def _root(kb_id: str) -> Path:
    return Path(settings.job_artifacts_dir) / "knowledge" / kb_id


def _text(item: dict) -> list[tuple[str, float]]:
    specs = " ".join(f"{k} {v}" for k, v in (item.get("specs") or {}).items())
    return [(item.get("name", ""), 3), (" ".join(item.get("keywords", [])), 3), (item.get("family", ""), 2),
            (item.get("kind", ""), 2), (item.get("summary", ""), 1), (" ".join(item.get("use_cases", [])), 1), (specs, 0.5)]


@lru_cache(maxsize=4)
def _load(kb_id: str, mtime: float) -> dict:
    kb = json.loads((_root(kb_id) / "kb.json").read_text())
    documents = []
    for item in kb["items"]:
        weights: dict[str, float] = {}
        for text, weight in _text(item):
            for token in _tokens(text):
                weights[token] = weights.get(token, 0.0) + weight
        documents.append(weights)
    df: dict[str, int] = {}
    for doc in documents:
        for token in doc:
            df[token] = df.get(token, 0) + 1
    idf = {t: math.log(1 + len(documents) / n) for t, n in df.items()}
    return {"kb": kb, "docs": documents, "idf": idf}


def load(kb_id: str | None) -> dict | None:
    if not kb_id or not re.fullmatch(r"[a-z0-9-]{1,64}", kb_id):
        return None
    path = _root(kb_id) / "kb.json"
    if not path.exists():
        return None
    return _load(kb_id, path.stat().st_mtime)


def search(base: dict, query: str, k: int = DETAIL_ITEMS) -> list[dict]:
    """Items ranked by weighted keyword overlap (TF-IDF), best first. Model numbers count
    whole ("xe9680") and by their digits ("9680")."""
    terms = {t for token in _tokens(query) for t in _tokens(SYNONYMS.get(token, token)) or [token]}
    terms |= {m for t in list(terms) for m in re.findall(r"\d{3,4}", t)}
    if not terms:
        return []
    fresh = bool(NEWEST.search(query))
    scored = []
    for item, doc in zip(base["kb"]["items"], base["docs"]):
        score = sum(doc.get(t, 0.0) * base["idf"].get(t, 0.0) for t in terms)
        score += sum(4.0 for t in terms if any(c.isdigit() for c in t) and any(t in key for key in doc if any(c.isdigit() for c in key)))
        if score > 0:
            # Current products over previous ones; "newest"/"last quarter" questions also
            # favour the latest dates (a later quarter over an earlier one).
            score *= STATUS_WEIGHT.get(item.get("status"), 1.0)
            if fresh:
                score *= 1 + 0.5 * _recency(item)
            scored.append((score, item))
    scored.sort(key=lambda s: -s[0])
    if not scored:
        return []
    best = scored[0][0]
    return [item for score, item in scored[:k] if score >= 0.3 * best]


def _recency(item: dict) -> float:
    """0 for 2024 or earlier .. 1 for late 2026, from the announced date."""
    match = re.match(r"(\d{4})(?:-(\d{2}))?", str(item.get("announced") or ""))
    if not match:
        return 0.3
    months = (int(match.group(1)) - 2024) * 12 + int(match.group(2) or 6)
    return max(0.0, min(1.0, months / 34))


def related(base: dict, query: str, context: str, k: int = DETAIL_ITEMS) -> list[dict]:
    """Items for this question, then the previous question's: a follow-up ("how much
    memory does it take?") is about the same products."""
    found = search(base, query, k)
    for item in search(base, context, 3) if context else []:
        if all(item["id"] != f["id"] for f in found):
            found.append(item)
    return found[:k]


def index_block(base: dict) -> str:
    kb = base["kb"]
    pinned = [i for i in kb["items"] if i["id"] in PINNED]
    lines = [f"{kb.get('company', 'Company')} knowledge (researched {kb.get('researched', 'recently')}). "
             "Everything we have facts on, one line each (name | what it is | status):"]
    for item in kb["items"]:
        status = item.get("status") or ""
        when = f", {item['announced']}" if item.get("announced") else ""
        specs = item.get("specs") or {}
        key = "; ".join(f"{k}: {specs[k]}"[:70] for k in INDEX_SPECS if k in specs)
        lines.append(f"{item['name']} | {item.get('kind', '')} | {status}{when}" + (f" | {key}" if key else ""))
    if pinned:
        lines.append(detail_block(pinned).replace("Full facts for the items most relevant to this question:", "Company facts:"))
    return "\n".join(lines)


def detail_block(items: list[dict]) -> str:
    if not items:
        return "No item matched this question closely: answer from the index above or say you do not have the detail."
    lines = ["Full facts for the items most relevant to this question:"]
    for item in items:
        specs = "; ".join(f"{k}: {v}" for k, v in (item.get("specs") or {}).items())
        uses = ", ".join(item.get("use_cases", [])[:4])
        lines.append(f"- {item['name']} ({item.get('kind', '')}, {item.get('status', '')}"
                     f"{', announced ' + item['announced'] if item.get('announced') else ''}): {item.get('summary', '')}"
                     + (f" Specs: {specs}." if specs else "") + (f" Used for: {uses}." if uses else ""))
    return "\n".join(lines)


def vocabulary(base: dict, limit: int = 90) -> str:
    """Words speech recognition should expect: product names and families."""
    seen: dict[str, None] = {}
    for item in base["kb"]["items"]:
        seen.setdefault(item.get("family", ""), None)
        seen.setdefault(re.sub(r"^Dell\s+", "", item["name"]), None)
    return ", ".join([w for w in seen if w][:limit])


def card(item: dict) -> dict:
    """What the page shows for an item the assistant talked about."""
    return {"id": item["id"], "name": item["name"], "kind": item.get("kind", ""), "status": item.get("status", ""),
            "specs": dict(list((item.get("specs") or {}).items())[:4]), "source": (item.get("sources") or [None])[0]}


def mentioned(base: dict, reply: str, candidates: list[dict], limit: int = 2) -> list[dict]:
    """Items the reply names (model numbers like "XE9680", or full product names), the
    retrieved ones first, then anything else in the knowledge base."""
    lowered = reply.lower()
    named = []
    ordered = candidates + [i for i in base["kb"]["items"] if all(i["id"] != c["id"] for c in candidates)]
    for item in ordered:
        short = re.sub(r"^dell\s+(poweredge\s+)?", "", item["name"].lower())
        if short and re.search(rf"\b{re.escape(short)}\b", lowered):
            named.append(item)
    return named[:limit]
