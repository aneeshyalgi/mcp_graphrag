"""Shared by measure.py and run_benchmark.py: paths, and the comparison of a graph with the labelled names."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cache import read_json, write_json  # noqa: E402
from triple_rules import plain_text  # noqa: E402

SAVED = HERE / "saved"
LABELS_FILE = HERE / "linking_labels.json"


def load(part):
    """What measure.py saved for one part."""
    result = read_json(SAVED / f"{part}.json", None)
    if result is None:
        raise SystemExit(f"benchmark/saved/{part}.json is missing: run  python benchmark/measure.py {part}")
    return result


def save(part, result):
    write_json(SAVED / f"{part}.json", result)


def compare_with_labels(store):
    """How a graph linked the labelled names: a list of names for each outcome.

    right   linked to an entity that is labelled as the same thing
    wrong   linked to an entity that is something else
    missed  became a new entity, although the same thing was already in the graph
    new     became a new entity, and rightly so
    """
    entity_of, entities_named = {}, {}
    for row in store.query(
        "MATCH (p:Page)-[m:MENTIONS]->(e:Entity) RETURN p.url AS url, m.name AS name, e.id AS id, e.name AS entity"
    ):
        entity_of[row["url"], plain_text(row["name"])] = row
        entities_named.setdefault(plain_text(row["name"]), set()).add(row["id"])
    outcome = {"right": [], "wrong": [], "missed": [], "new": []}
    for label in read_json(LABELS_FILE, []):
        name = plain_text(label["name"])
        linked = entity_of[label["url"], name]
        same_thing = set().union(*(entities_named.get(plain_text(same), ()) for same in label["same"]))
        if linked["id"] == name:  # an entity has the id of its first name
            kind = "missed" if label["same"] else "new"
        else:
            kind = "right" if linked["id"] in same_thing else "wrong"
        outcome[kind].append({"name": label["name"], "entity": linked["entity"], "page": label["page"]})
    return outcome


def graph_numbers(store):
    """Entities in a graph, and how many of them connect two or more pages."""
    [row] = store.query("MATCH (e:Entity) RETURN count(*) AS entities, sum(CASE WHEN e.pages > 1 THEN 1 ELSE 0 END) AS shared")
    return {"entities": row["entities"], "shared": int(row["shared"])}
