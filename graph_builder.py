"""Build the knowledge graph once, and open the saved one on every later start.

Building adds the pages first, then the facts page by page: each name in a
page's facts is linked to an entity of the pages before it, or becomes a new
entity (entity_linking.py). The finished graph is one file,
cache/graph.lbdb. It is only built again when something that decides its
content has changed: the dataset, the facts, a model, the rules, the link
threshold or this code.
"""
from collections import defaultdict
from pathlib import Path

import ladybug

from cache import CACHE_DIR, fingerprint
from config import (
    LINK_THRESHOLD,
    OPENAI_DECISION_MODEL,
    OPENAI_EMBEDDING_DIMENSIONS,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_MODEL,
    OPENAI_REASONING_EFFORT,
)
from data import DATASET_REVISION, load_corpus_documents
from embeddings import EMBEDDING_CACHE_FILE, Embedder
from entity_linking import LINK_CACHE_FILE, EntityLinker
from extraction import TRIPLE_CACHE_FILE, extract_triples
from graph_store import GraphStore
from prompts import EXTRACTION_RULES, LINKING_RULES
from triple_rules import plain_text

GRAPH_FILE = CACHE_DIR / "graph.lbdb"
_BUILD_CODE = ("data.py", "triple_rules.py", "graph_store.py", "entity_linking.py", "graph_builder.py")


def open_graph(refresh=False):
    """The app's graph, open for reading; built first if it is missing or out of date.

    ``refresh`` asks the model for the facts of every page again.
    """
    store = None if refresh else open_saved_graph()
    if store:
        return store

    documents = load_corpus_documents()
    triples, _, complete = extract_triples(documents, refresh=refresh)
    print("\nBuilding the knowledge graph...")
    new_file = GRAPH_FILE.with_name("new_" + GRAPH_FILE.name)
    store, linker = build_graph(new_file, documents, triples, Embedder(EMBEDDING_CACHE_FILE))
    print(f"Entity linking: {linker.tokens}.")
    if complete:  # otherwise the next start tries the missing pages again
        store.set_info("build", _build_key())
    store.close()
    try:
        new_file.replace(GRAPH_FILE)
    except PermissionError:
        raise SystemExit(f"{GRAPH_FILE} is open in another program. Close it and start again.") from None
    return GraphStore(GRAPH_FILE)


def build_graph(path, documents, triples, embed, threshold=LINK_THRESHOLD, link_file=LINK_CACHE_FILE):
    """Build a graph in a new file; returns ``(store, linker)``, the store still open for writing."""
    store = GraphStore.create(path)
    store.add_pages(documents, embed([document["text"] for document in documents]))
    embed([triple[side].strip() for triple in triples for side in ("head", "tail")])  # all names in a few calls

    facts_on = defaultdict(list)
    for triple in triples:
        facts_on[triple["source_url"]].append(triple)
    linker = EntityLinker(store, embed, threshold, link_file)
    for document in documents:
        facts = facts_on[document["url"]]
        if not facts:
            continue
        entity_of = linker.link_page(document, facts)
        store.add_facts(
            [
                {
                    "head": entity_of[plain_text(fact["head"])],
                    "tail": entity_of[plain_text(fact["tail"])],
                    "relation": fact["relation"],
                    "evidence": fact["evidence"],
                    "url": document["url"],
                }
                for fact in facts
            ]
        )
    linker.save()
    return store, linker


def open_saved_graph():
    """The saved graph, or None if it is missing, unreadable or built from something else."""
    if not GRAPH_FILE.exists():
        return None
    try:
        store = GraphStore(GRAPH_FILE)
    except RuntimeError:  # for example written by another LadybugDB version
        return None
    if store.info("build") == _build_key():
        return store
    store.close()
    return None


def _build_key():
    """Fingerprint of everything that decides what the graph looks like."""
    folder = Path(__file__).resolve().parent
    files = [folder / name for name in _BUILD_CODE] + [TRIPLE_CACHE_FILE]
    return fingerprint(
        ladybug.__version__,
        DATASET_REVISION,
        *(OPENAI_MODEL, OPENAI_REASONING_EFFORT, EXTRACTION_RULES),
        *(OPENAI_EMBEDDING_MODEL, OPENAI_EMBEDDING_DIMENSIONS),
        *(OPENAI_DECISION_MODEL, LINKING_RULES, LINK_THRESHOLD),
        *(path.read_text(encoding="utf-8") for path in files if path.exists()),
    )
