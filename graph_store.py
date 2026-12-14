"""The knowledge graph, stored in LadybugDB.

LadybugDB (https://ladybugdb.com) is a graph database that runs inside the
app: no server, and the whole graph is one file. It replaces NetworkX, which
kept the graph in memory only, so it had to be built again at every start.
The graph is queried with Cypher, the usual query language for graphs.

  (Page)-[LINKS_TO]->(Page or Resource)   a link on the page; a Resource is a
                                          link target outside the corpus
  (Page)-[IN_SECTION]->(Section)          the product the page title names
  (Page)-[HAS_SECTION]->(Section)         a heading with its own address
  (Page)-[MENTIONS]->(Entity)             a name on the page, with the score
                                          that linked it (entity_linking.py)
  (Entity)-[FACT]->(Entity)               an extracted fact, with its relation,
                                          the quote that states it and its page

Pages and entities also hold their embedding, so the database finds the ones
closest in meaning to a question or a name.
"""
from pathlib import Path

import ladybug

from config import OPENAI_EMBEDDING_DIMENSIONS

# Load LadybugDB's own library now. Otherwise the first graph that is opened loads it, and version
# 0.18.3 fails if several threads open their first graph at the same moment, as in the MCP server.
ladybug.Database.get_version()

_VECTOR = f"FLOAT[{OPENAI_EMBEDDING_DIMENSIONS}]"
_SCHEMA = (
    f"CREATE NODE TABLE Page (url STRING PRIMARY KEY, title STRING, text STRING, embedding {_VECTOR})",
    "CREATE NODE TABLE Section (id STRING PRIMARY KEY, name STRING)",
    "CREATE NODE TABLE Resource (url STRING PRIMARY KEY, name STRING)",
    "CREATE NODE TABLE Entity (id STRING PRIMARY KEY, name STRING, type STRING, aliases STRING[], page STRING, "
    f"quote STRING, pages INT64, embedding {_VECTOR})",
    "CREATE REL TABLE LINKS_TO (FROM Page TO Page, FROM Page TO Resource, text STRING)",
    "CREATE REL TABLE IN_SECTION (FROM Page TO Section)",
    "CREATE REL TABLE HAS_SECTION (FROM Page TO Section)",
    "CREATE REL TABLE MENTIONS (FROM Page TO Entity, name STRING, score DOUBLE)",
    "CREATE REL TABLE FACT (FROM Entity TO Entity, relation STRING, evidence STRING, source_url STRING)",
    "CREATE NODE TABLE Info (key STRING PRIMARY KEY, value STRING)",
)
_ROWS_PER_INSERT = 500


class GraphStore:
    """One LadybugDB file. Open it for reading, or create a new one with ``create``."""

    def __init__(self, path, read_only=True):
        self.path = Path(path)
        self._database = ladybug.Database(str(self.path), read_only=read_only)
        self._connection = ladybug.Connection(self._database)

    @classmethod
    def create(cls, path):
        """A new, empty graph; replaces the file at ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        for old in (path, path.with_name(path.name + ".wal")):
            old.unlink(missing_ok=True)
        store = cls(path, read_only=False)
        for statement in _SCHEMA:
            store.query(statement)
        return store

    def close(self):
        self._connection.close()
        self._database.close()

    def query(self, cypher, **parameters):
        """Run one Cypher statement; returns the rows as a list of dicts."""
        return list(self._connection.execute(cypher, parameters).rows_as_dict())

    def _insert(self, cypher, rows):
        """Run ``UNWIND $rows AS row <cypher>``, a few hundred rows at a time."""
        for start in range(0, len(rows), _ROWS_PER_INSERT):
            self.query(f"UNWIND $rows AS row {cypher}", rows=rows[start:start + _ROWS_PER_INSERT])

    # ------------------------------------------------------------ building

    def add_pages(self, documents, vectors):
        """Add the pages with their sections and links."""
        pages = {document["url"] for document in documents}
        products, headings, resources = {}, {}, {}
        in_section, has_section, page_links, resource_links = [], [], {}, {}
        for document in documents:
            url = document["url"]
            for name in document["breadcrumbs"]:
                products[f"product:{name}"] = name
                in_section.append({"url": url, "id": f"product:{name}"})
            for section in document["sections"]:
                section_id = f"{url}#{section['id']}"
                if section_id not in headings:
                    headings[section_id] = section["name"]
                    has_section.append({"url": url, "id": section_id})
            for link in document["links"]:
                if not link["text"] or link["url"] == url:  # an icon, or a jump on the same page
                    continue
                target = (url, link["url"], link["text"])
                if link["url"] in pages:
                    page_links[target] = None
                else:
                    resources.setdefault(link["url"], link["name"])
                    resource_links[target] = None

        self._insert(
            f"CREATE (:Page {{url: row.url, title: row.title, text: row.text, embedding: CAST(row.embedding, '{_VECTOR}')}})",
            [
                {"url": d["url"], "title": d["title"], "text": d["text"], "embedding": vector}
                for d, vector in zip(documents, vectors)
            ],
        )
        self._insert(
            "CREATE (:Section {id: row.id, name: row.name})",
            [{"id": key, "name": name} for key, name in {**products, **headings}.items()],
        )
        self._insert(
            "CREATE (:Resource {url: row.url, name: row.name})",
            [{"url": url, "name": name} for url, name in resources.items()],
        )
        for relation, rows in (("IN_SECTION", in_section), ("HAS_SECTION", has_section)):
            self._insert(
                f"MATCH (p:Page {{url: row.url}}), (s:Section {{id: row.id}}) CREATE (p)-[:{relation}]->(s)", rows
            )
        for label, links in (("Page", page_links), ("Resource", resource_links)):
            self._insert(
                f"MATCH (p:Page {{url: row.url}}), (t:{label} {{url: row.target}}) CREATE (p)-[:LINKS_TO {{text: row.text}}]->(t)",
                [{"url": url, "target": target, "text": text} for url, target, text in links],
            )

    def add_entities(self, entities):
        """Add entities: ``id``, ``name``, ``type``, the ``page`` title and ``quote`` they were found with, ``embedding``."""
        self._insert(
            "CREATE (:Entity {id: row.id, name: row.name, type: row.type, aliases: [row.name], page: row.page, "
            f"quote: row.quote, pages: 0, embedding: CAST(row.embedding, '{_VECTOR}')}})",
            entities,
        )

    def add_mentions(self, mentions):
        """Connect pages with the entities their names were linked to.

        Each mention has ``url``, ``entity``, ``name`` (as the page writes it)
        and ``score``. The entity's aliases and its number of pages are kept up
        to date.
        """
        self._insert(
            "MATCH (p:Page {url: row.url}), (e:Entity {id: row.entity}) "
            "CREATE (p)-[:MENTIONS {name: row.name, score: row.score}]->(e)",
            mentions,
        )
        names, urls = {}, {}
        for mention in mentions:
            names.setdefault(mention["entity"], {})[mention["name"]] = None
            urls.setdefault(mention["entity"], set()).add(mention["url"])
        self._insert(
            "MATCH (e:Entity {id: row.id}) SET e.aliases = list_distinct(list_concat(e.aliases, row.names)), "
            "e.pages = e.pages + row.pages",
            [{"id": entity, "names": list(names[entity]), "pages": len(urls[entity])} for entity in names],
        )

    def add_facts(self, facts):
        """Add facts: ``head`` and ``tail`` (entity ids), ``relation``, ``evidence``, ``url``."""
        self._insert(
            "MATCH (h:Entity {id: row.head}), (t:Entity {id: row.tail}) "
            "CREATE (h)-[:FACT {relation: row.relation, evidence: row.evidence, source_url: row.url}]->(t)",
            facts,
        )

    def set_info(self, key, value):
        self.query("MERGE (i:Info {key: $key}) SET i.value = $value", key=key, value=value)

    def info(self, key):
        rows = self.query("MATCH (i:Info {key: $key}) RETURN i.value AS value", key=key)
        return rows[0]["value"] if rows else None

    # ------------------------------------------------------------- reading

    def similar_pages(self, vector, limit):
        """The pages closest in meaning to a vector, best first."""
        return self.query(
            "MATCH (p:Page) "
            f"WITH p, array_cosine_similarity(p.embedding, CAST($vector, '{_VECTOR}')) AS similarity "
            "RETURN p.url AS url, p.title AS title, p.text AS text, similarity "
            "ORDER BY similarity DESC, url LIMIT $limit",
            vector=vector,
            limit=limit,
        )

    def similar_entities(self, vector, limit):
        """The entities whose name is closest in meaning to a vector, best first."""
        return self.query(
            "MATCH (e:Entity) "
            f"RETURN e.id AS id, array_cosine_similarity(e.embedding, CAST($vector, '{_VECTOR}')) AS similarity "
            "ORDER BY similarity DESC, id LIMIT $limit",
            vector=vector,
            limit=limit,
        )

    def walk(self, entities, steps, max_pages):
        """The given entities and those up to ``steps`` facts away: ``{id: steps}``.

        The walk does not go to or through entities named on more than
        ``max_pages`` pages, because nearly everything is connected with
        "Wix Editor". Given entities always count, but if they are that
        common, the walk does not start from them.
        """
        rows = self.query(
            f"MATCH (start:Entity)-[path:FACT*0..{steps} (r, n | WHERE n.pages <= $max_pages)]-(near:Entity) "
            "WHERE start.id IN $entities AND start.pages <= $max_pages AND near.pages <= $max_pages "
            "RETURN near.id AS id, min(length(path)) AS steps",
            entities=entities,
            max_pages=max_pages,
        )
        return {row["id"]: row["steps"] for row in rows} | dict.fromkeys(entities, 0)

    def facts_about(self, entities, vector):
        """The facts that have one of the entities as head or tail.

        Each has ``head_id``, ``head``, ``relation``, ``tail_id``, ``tail``, ``evidence``, its page
        (``url``, ``title``) and the page's ``similarity`` to the vector.
        """
        return self.query(
            "MATCH (head:Entity)-[fact:FACT]->(tail:Entity), (page:Page) "
            "WHERE (head.id IN $entities OR tail.id IN $entities) AND page.url = fact.source_url "
            "RETURN head.id AS head_id, head.name AS head, fact.relation AS relation, tail.id AS tail_id, "
            "tail.name AS tail, fact.evidence AS evidence, page.url AS url, page.title AS title, "
            f"array_cosine_similarity(page.embedding, CAST($vector, '{_VECTOR}')) AS similarity",
            entities=entities,
            vector=vector,
        )

    def links(self, url):
        """The links on a page, then the links to it.

        Each has the page with the link (``url``, ``title``), the link's
        ``text`` and where it leads (``target_url``, ``target``).
        """
        link = "RETURN page.url AS url, page.title AS title, link.text AS text, other.url AS target_url"
        on_page = self.query(
            f"MATCH (page:Page {{url: $url}})-[link:LINKS_TO]->(other) {link}, "
            "coalesce(other.title, other.name) AS target ORDER BY target, text, target_url",
            url=url,
        )
        to_page = self.query(
            f"MATCH (page:Page)-[link:LINKS_TO]->(other:Page {{url: $url}}) {link}, "
            "other.title AS target ORDER BY title, text",
            url=url,
        )
        return on_page + to_page

    def entities(self):
        """Every entity, without its embedding."""
        return self.query(
            "MATCH (e:Entity) RETURN e.id AS id, e.name AS name, e.type AS type, e.aliases AS aliases, "
            "e.page AS page, e.quote AS quote ORDER BY id"
        )

    def counts(self):
        """How many nodes and relationships of each kind the graph has."""
        nodes = self.query("MATCH (n) RETURN label(n) AS kind, count(*) AS number")
        edges = self.query("MATCH ()-[r]->() RETURN label(r) AS kind, count(*) AS number")
        return {row["kind"]: row["number"] for row in nodes + edges if row["kind"] != "Info"}
