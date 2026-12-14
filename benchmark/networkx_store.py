"""The same graph in NetworkX, kept the way the app kept it before LadybugDB.

Everything is loaded into memory at each start, and vectors are compared one
by one in Python. The class has the methods of graph_store.GraphStore that
retriever.py uses, so the same retriever runs on both.
"""
import math

import networkx as nx

from cache import read_json, write_json
from embeddings import pack, unpack


def export(store, path):
    """Write the graph of a GraphStore to one JSON file."""
    nodes = {
        "pages": "MATCH (n:Page) RETURN n.url AS id, n.title AS title, n.text AS text, n.embedding AS embedding",
        "entities": "MATCH (n:Entity) RETURN n.id AS id, n.name AS name, n.type AS type, n.aliases AS aliases, "
        "n.page AS page, n.quote AS quote, n.pages AS pages, n.embedding AS embedding",
    }
    edges = {
        "links": "MATCH (a:Page)-[r:LINKS_TO]->(b:Page) RETURN a.url AS head, b.url AS tail, r.text AS text",
        "mentions": "MATCH (a:Page)-[r:MENTIONS]->(b:Entity) RETURN a.url AS head, b.id AS tail, r.name AS name",
        "facts": "MATCH (a:Entity)-[r:FACT]->(b:Entity) RETURN a.id AS head, b.id AS tail, "
        "r.relation AS relation, r.evidence AS evidence, r.source_url AS url",
    }
    data = {kind: store.query(cypher) for kind, cypher in {**nodes, **edges}.items()}
    for node in data["pages"] + data["entities"]:  # a length of exactly 1, so that a product of two is their cosine similarity
        length = math.hypot(*node["embedding"])
        node["embedding"] = pack([number / length for number in node["embedding"]])
    write_json(path, data, compact=True)


class NetworkXStore:
    def __init__(self, path):
        data = read_json(path, None)
        self.graph = nx.MultiDiGraph()
        for kind in ("pages", "entities"):
            for node in data[kind]:
                self.graph.add_node((kind, node["id"]), **{**node, "embedding": unpack(node["embedding"])})
        for kind, head, tail in (("links", "pages", "pages"), ("mentions", "pages", "entities"), ("facts", "entities", "entities")):
            for edge in data[kind]:
                self.graph.add_edge((head, edge["head"]), (tail, edge["tail"]), kind=kind, **edge)

    def _nodes(self, kind):
        return [node for key, node in self.graph.nodes(data=True) if key[0] == kind]

    def _similarity(self, node, vector):
        return sum(a * b for a, b in zip(node["embedding"], vector))

    def _closest(self, kind, vector, limit):
        scored = [(-self._similarity(node, vector), node["id"], node) for node in self._nodes(kind)]
        return sorted(scored, key=lambda item: item[:2])[:limit]

    def similar_pages(self, vector, limit):
        return [
            {"url": url, "title": node["title"], "text": node["text"], "similarity": -score}
            for score, url, node in self._closest("pages", vector, limit)
        ]

    def similar_entities(self, vector, limit):
        return [{"id": entity, "similarity": -score} for score, entity, _ in self._closest("entities", vector, limit)]

    def entities(self):
        return sorted(self._nodes("entities"), key=lambda node: node["id"])

    def _facts_of(self, entity):
        """(key, fact) for every fact with this entity as head or tail."""
        node = ("entities", entity)
        edges = [*self.graph.out_edges(node, keys=True, data=True), *self.graph.in_edges(node, keys=True, data=True)]
        return [((head, tail, key), edge) for head, tail, key, edge in edges if edge["kind"] == "facts"]

    def walk(self, entities, steps, max_pages):
        def small(entity):
            return self.graph.nodes["entities", entity]["pages"] <= max_pages

        found = {entity: 0 for entity in entities if small(entity)}
        edge_of_walk = list(found)
        for step in range(1, steps + 1):
            near = {side for entity in edge_of_walk for _, fact in self._facts_of(entity) for side in (fact["head"], fact["tail"])}
            edge_of_walk = [entity for entity in near if entity not in found and small(entity)]
            found.update(dict.fromkeys(edge_of_walk, step))
        return found | dict.fromkeys(entities, 0)

    def facts_about(self, entities, vector):
        facts = dict(fact for entity in entities for fact in self._facts_of(entity))
        rows = []
        for fact in facts.values():
            page = self.graph.nodes["pages", fact["url"]]
            rows.append(
                {
                    "head_id": fact["head"],
                    "head": self.graph.nodes["entities", fact["head"]]["name"],
                    "relation": fact["relation"],
                    "tail_id": fact["tail"],
                    "tail": self.graph.nodes["entities", fact["tail"]]["name"],
                    "evidence": fact["evidence"],
                    "url": fact["url"],
                    "title": page["title"],
                    "similarity": self._similarity(page, vector),
                }
            )
        return rows
