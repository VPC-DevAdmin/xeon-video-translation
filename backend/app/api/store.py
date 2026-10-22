"""The store a persona works in: catalog search for grounded product recommendations,
wayfinding, and the vocabulary speech recognition should expect.

A store lives under JOB_ARTIFACTS_DIR/stores/<id>/ as catalog.json and layout.json
(data/demo-store/make_store.py builds the simulated one). A persona opts in with a
"store" field in its record."""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from ..config import settings

# Words customers use for things the catalog names differently.
SYNONYMS = {"paintbrush": "paint brush", "lawnmower": "lawn mower", "mower": "mower", "weedeater": "string trimmer",
            "sheetrock": "drywall", "wallboard": "drywall", "mud": "joint compound", "spackle": "spackling",
            "teflon": "ptfe thread tape", "romex": "wire", "lightbulb": "light bulbs", "bulb": "bulbs",
            "bathroom": "bathroom bath", "toilet": "toilet", "faucet": "faucet", "sealant": "caulk sealant",
            "glue": "glue adhesive", "weatherstrip": "weatherstripping", "draft": "drafts", "drafty": "drafts",
            "mold": "mold mildew", "mildew": "mildew mold", "screw": "screws", "nail": "nails", "anchor": "anchors",
            "outlet": "outlet receptacle", "plug": "outlet", "lumber": "lumber", "board": "lumber"}
STOP = set("a an and are as at be by can could do does for from have how i if in into is it its me my of on or "
           "please should so that the their them then there these they this to up use want was we what when where "
           "which who why will with would you your about any best get need good kind some like just also find".split())


def _root(directory: str) -> Path:
    return Path(settings.job_artifacts_dir) / "stores" / directory


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower().replace("’", "'"))
    out = []
    for word in words:
        word = word.replace("'", "")
        if word in STOP or len(word) < 2:
            continue
        out.append(word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word)
    return out


@lru_cache(maxsize=8)
def _load(store_id: str, mtime: float) -> dict:
    root = _root(store_id)
    catalog = json.loads((root / "catalog.json").read_text())
    layout_path = root / "layout.json"
    layout = json.loads(layout_path.read_text()) if layout_path.exists() else None
    documents = []
    for product in catalog["products"]:
        fields = ((product["name"], 3), (" ".join(product.get("keywords", [])), 3),
                  (product["department"], 2), (product.get("description", ""), 1))
        weights: dict[str, float] = {}
        for text, weight in fields:
            for token in _tokens(text):
                weights[token] = weights.get(token, 0.0) + weight
        for phrase in product.get("keywords", []):
            parts = _tokens(phrase)
            if len(parts) == 2:                              # "paint brush" also matches "paintbrush"
                weights[parts[0] + parts[1]] = weights.get(parts[0] + parts[1], 0.0) + 3
        documents.append(weights)
    df: dict[str, int] = {}
    for doc in documents:
        for token in doc:
            df[token] = df.get(token, 0) + 1
    idf = {t: math.log(1 + len(documents) / n) for t, n in df.items()}
    return {"catalog": catalog, "layout": layout, "docs": documents, "idf": idf}


def load(store_id: str | None) -> dict | None:
    if not store_id or not re.fullmatch(r"[a-z0-9-]{1,64}", store_id):
        return None
    path = _root(store_id) / "catalog.json"
    if not path.exists():
        return None
    return _load(store_id, path.stat().st_mtime)


def search(store: dict, query: str, k: int = 6) -> list[dict]:
    """Products ranked by weighted keyword overlap (TF-IDF), best first."""
    terms = []
    for token in _tokens(query):
        terms += _tokens(SYNONYMS.get(token, token)) or [token]
    if not terms:
        return []
    scored = []
    for product, doc in zip(store["catalog"]["products"], store["docs"]):
        score = sum(doc.get(t, 0.0) * store["idf"].get(t, 0.0) for t in set(terms))
        if score > 0:
            scored.append((score, product))
    scored.sort(key=lambda s: -s[0])
    if not scored:
        return []
    best = scored[0][0]
    return [p for s, p in scored[:k] if s >= 0.35 * best]


def related(store: dict, query: str, context: str, k: int = 8) -> list[dict]:
    """Products for this question, then the previous question's: a follow-up ("what else
    can I use?", "is that one cheaper?") is about the same products."""
    found = search(store, query, k=6)
    for product in search(store, context, k=4) if context else []:
        if all(product["sku"] != p["sku"] for p in found):
            found.append(product)
    return found[:k]


def locations(store: dict, text: str) -> list[dict]:
    """Aisles or sections a reply sends the customer to ("aisle 3", "section G5")."""
    aisles = store["catalog"]["aisles"]
    seen: dict[str, None] = {}
    for match in re.finditer(r"\baisle\s+(\d{1,2})\b|\b([GL]\d)\b", text, flags=re.I):
        aisle = (match.group(1) or match.group(2)).upper()
        if aisle in aisles:
            seen.setdefault(aisle, None)
    return [{"aisle": a, "department": aisles[a]} for a in list(seen)[:2]]


def vocabulary(store: dict, limit: int = 80) -> str:
    """Words speech recognition should expect: brands and product terms."""
    seen: dict[str, None] = {}
    for product in store["catalog"]["products"]:
        seen.setdefault(product["brand"], None)
        for keyword in product.get("keywords", []):
            seen.setdefault(keyword, None)
    return ", ".join(list(seen)[:limit])


# A store this small is listed in full: every product is in front of the model, so a
# lookup can never miss one, and the unchanged prefix stays in the LLM server's cache
# (~4k tokens for the demo store: +0.04 s to the first token once cached). Larger
# catalogs get the products matching the question instead (related()).
FULL_CATALOG_MAX = 400


def listed(store: dict, query: str, context: str) -> list[dict] | None:
    """Products to put in front of the model: None means the full catalog."""
    if len(store["catalog"]["products"]) <= FULL_CATALOG_MAX:
        return None
    return related(store, query, context)


def highlight_block(products: list[dict]) -> str:
    """The products most relevant to this question, repeated after the full list: a model
    reading a long list loses details (a mower given a nearby department's aisle);
    restating the likely ones right before the question keeps their facts exact."""
    if not products:
        return ""
    lines = ["Most relevant to this question (exact facts):"]
    for p in products:
        stock = "out of stock" if not p["stock"] else f"{p['stock']} in stock"
        lines.append(f"{p['sku']} | {p['name']} | {p['size']} | ${p['price']:.2f} | {p['location']} | {stock}")
    return "\n".join(lines)


def prompt_block(store: dict, products: list[dict] | None) -> str:
    """Store facts and inventory (`products`, or None for the whole catalog) for the model's instructions."""
    info = store["catalog"]["store"]
    aisles = store["catalog"]["aisles"]
    departments = "; ".join(f"{name} (aisle {aisle})" if aisle[0].isdigit() else
                            f"{name} ({'garden center' if aisle.startswith('G') else 'lumber yard'} {aisle})"
                            for aisle, name in aisles.items())
    lines = [f"You work at {info['name']}. Hours: {info['hours']}. Services: {'; '.join(info['services'])}.",
             f"Departments: {departments}."]
    if products is None:
        products = store["catalog"]["products"]
        lines.append("Inventory, complete: we carry these products and nothing else "
                     "(SKU | product | size | price | location | stock | notes):")
    elif products:
        lines.append("Matching inventory (SKU | product | size | price | location | stock | notes):")
    if products:
        for p in products:
            stock = "out of stock" if not p["stock"] else f"{p['stock']} in stock"
            lines.append(f"{p['sku']} | {p['name']} | {p['size']} | ${p['price']:.2f} | {p['location']} | {stock} | {p['description']}")
    else:
        lines.append("No inventory matched this question: do not name any product or brand.")
    return "\n".join(lines)


def card(product: dict) -> dict:
    """What the page shows for a product the assistant recommended."""
    keys = ("sku", "name", "size", "price", "department", "aisle", "bay", "location", "stock")
    return {k: product[k] for k in keys}
