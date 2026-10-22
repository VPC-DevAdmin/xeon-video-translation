import json
import shutil
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[2] / "data" / "demo-store"


@pytest.fixture
def shop(tmp_path, monkeypatch):
    from app.api import store
    from app.config import settings
    root = tmp_path / "stores" / "hearthstone-demo"
    root.mkdir(parents=True)
    for name in ("catalog.json", "layout.json"):
        shutil.copy(DATA / name, root / name)
    monkeypatch.setattr(settings, "job_artifacts_dir", tmp_path)
    store._load.cache_clear()
    return store, store.load("hearthstone-demo")


def test_search_finds_the_products_a_customer_means(shop):
    store, data = shop
    names = lambda q: [p["name"] for p in store.search(data, q)]  # noqa: E731
    assert any("Primer" in n for n in names("What primer should I use in a bathroom with mildew?"))
    assert any("Joint Compound" in n for n in names("I need some mud for drywall"))
    assert any("Mower" in n for n in names("Do you have lawn mowers?"))
    assert store.search(data, "the of and") == []


def test_store_lookup_rejects_unknown_or_unsafe_ids(shop):
    store, _ = shop
    assert store.load(None) is None and store.load("../etc") is None and store.load("missing") is None


def test_prompt_lists_inventory_with_locations(shop):
    store, data = shop
    products = store.search(data, "angled brush for cutting in")
    block = store.prompt_block(data, products)
    assert "aisle 2" in block and products[0]["sku"] in block and "Departments:" in block


def test_reply_is_spoken_text_and_named_products_come_from_the_sku_line():
    from app.api import assistant
    candidates = [{"sku": "100100", "name": "Zinsser Bonding Primer"}, {"sku": "100107", "name": "KILZ Drywall Primer-Sealer"}]
    text, named = assistant._split_products(
        "Use a bonding primer first.\n\n- Then two coats of paint.\nPRODUCTS: 100107", candidates)
    assert text == "Use a bonding primer first. Then two coats of paint."
    assert [p["sku"] for p in named] == ["100107"]
    text, named = assistant._split_products("The Zinsser Bonding Primer in aisle 1 grips tile.", candidates)
    assert [p["sku"] for p in named] == ["100100"] and "PRODUCTS" not in text


def test_compound_and_follow_up_questions_find_products(shop):
    store, data = shop
    assert any("Brush" in p["name"] for p in store.search(data, "What kind of paintbrush should I use?"))
    follow = store.related(data, "I don't like that brand. What else can I use?", "What kind of paintbrush should I use?")
    assert sum("Brush" in p["name"] for p in follow) >= 2


def test_locations_in_a_reply_map_to_departments(shop):
    store, data = shop
    assert store.locations(data, "Brushes are in aisle 2, and mowers are in section G5.") == [
        {"aisle": "2", "department": "Paint Supplies"}, {"aisle": "G5", "department": "Outdoor Power Equipment"}]
    assert store.locations(data, "Aisle 99 has nothing.") == []


def test_small_store_is_listed_in_full(shop):
    store, data = shop
    assert store.listed(data, "anything", "") is None
    block = store.prompt_block(data, None)
    assert "Inventory, complete" in block and all(p["sku"] in block for p in data["catalog"]["products"])


def test_highlight_restates_the_likely_products_exactly(shop):
    store, data = shop
    block = store.highlight_block(store.related(data, "Where can I find a gas lawnmower?", "", k=5))
    assert "Snapper Gas Push Mower" in block and "garden center section G5, bay 1" in block
    assert store.highlight_block([]) == ""


def test_knowledge_search_prefers_current_and_latest(tmp_path, monkeypatch):
    import json
    from app.api import knowledge
    monkeypatch.setattr(knowledge.settings, "job_artifacts_dir", tmp_path)
    items = [
        {"id": "q1", "name": "Q1 fiscal 2027 results", "kind": "quarterly results", "status": "previous", "announced": "2026-05",
         "summary": "First quarter revenue.", "keywords": ["first quarter", "earnings"], "sources": ["https://x"]},
        {"id": "q2", "name": "Q2 fiscal 2027 results", "kind": "quarterly results", "status": "current", "announced": "2026-09",
         "summary": "Second quarter revenue.", "keywords": ["quarterly results", "earnings"], "sources": ["https://x"]},
        {"id": "xe9785", "name": "Dell PowerEdge XE9785", "kind": "eight-GPU AI server", "status": "current", "announced": "2025-05",
         "summary": "AMD eight-GPU server.", "specs": {"gpus": "8x MI355X"}, "keywords": ["xe9785"], "sources": ["https://x"]}]
    (tmp_path / "knowledge" / "test").mkdir(parents=True)
    (tmp_path / "knowledge" / "test" / "kb.json").write_text(json.dumps({"company": "Dell", "items": items}))
    kb = knowledge.load("test")
    assert knowledge.search(kb, "How did you do last quarter?")[0]["id"] == "q2"
    assert knowledge.search(kb, "tell me about the 9785")[0]["id"] == "xe9785"
    assert "gpus: 8x MI355X" in knowledge.index_block(kb)
    assert [i["id"] for i in knowledge.mentioned(kb, "The XE9785 is the AMD one.", [])] == ["xe9785"]
    assert knowledge.load("../etc") is None
