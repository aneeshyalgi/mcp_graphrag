"""Find what an answer needs: the help pages closest to the question, and graph facts from other pages.

  pages     the page search compares the question with every page by meaning;
            the best MAX_PAGES are used with their full text.
  entities  the things the question asks about (entity_linking.py).
  facts     the graph is walked from these entities, at most MAX_STEPS facts
            away. Facts of the pages above are left out, because their text is
            already there. So the graph adds facts from pages that the page
            search did not find: first the ones about the entities themselves,
            then the ones further away.

If the customer asks for links, all links of the best page come first.
"""
from collections import Counter, namedtuple

from entity_linking import EntityLinker

MAX_PAGES = 4
MAX_STEPS = 3
MAX_FACTS = 25
MAX_FACTS_PER_PAGE = 5
MAX_LINKS = 50  # for a question about links; no page here has more than 38
# An entity named on more pages than this connects nearly everything with
# everything ("Wix Editor", "site's dashboard"), so the walk does not go
# through it. If the question is about such an entity, its own facts are used.
MAX_PAGES_PER_ENTITY = 10

Context = namedtuple("Context", "pages entities facts")


class Retriever:
    """Searches one graph store; ``embed`` turns the question into a vector."""

    def __init__(self, store, embed):
        self.store = store
        self.embed = embed
        self.linker = EntityLinker(store, embed)

    def search(self, question, all_facts=False):
        """The ``Context`` for a question.

        ``all_facts`` keeps the facts of the pages found, for a caller that does not read their text.
        """
        [vector] = self.embed([question])
        pages = self.store.similar_pages(vector, MAX_PAGES)
        entities, asks_for_links = self.linker.link_question(question, vector)
        links = self._links(pages[0])[:MAX_LINKS] if asks_for_links else []
        known_pages = set() if all_facts else {page["url"] for page in pages}
        limit = MAX_FACTS + (MAX_PAGES * MAX_FACTS_PER_PAGE if all_facts else 0)
        facts = self._facts([entity["id"] for entity in entities], vector, known_pages)
        return Context(pages, entities, links + facts[:max(limit - len(links), 0)])

    def _facts(self, entities, vector, known_pages):
        """Facts near the entities, the nearest first; of equally near ones, the closest page first."""
        steps = self.store.walk(entities, MAX_STEPS - 1, MAX_PAGES_PER_ENTITY) if entities else {}
        if not steps:
            return []
        far = MAX_STEPS
        rows = [row for row in self.store.facts_about(list(steps), vector) if row["url"] not in known_pages]
        rows.sort(
            key=lambda row: (
                min(steps.get(row["head_id"], far), steps.get(row["tail_id"], far)),
                -row["similarity"],
                row["url"],
                row["head"],
                row["tail"],
                row["relation"],
            )
        )
        used, seen, facts = Counter(), set(), []
        for row in rows:
            fact = f'{row["head"]} --{row["relation"]}--> {row["tail"]}'
            if fact not in seen and used[row["url"]] < MAX_FACTS_PER_PAGE:
                seen.add(fact)  # other pages often state the same
                used[row["url"]] += 1
                facts.append({"url": row["url"], "title": row["title"], "text": f'{fact}. Evidence: "{row["evidence"]}"'})
        return facts

    def _links(self, page):
        return [
            {
                "url": link["url"],
                "title": link["title"],
                "text": f'{link["title"]} --LINKS_TO ("{link["text"]}")--> {link["target"]} [{link["target_url"]}]',
            }
            for link in self.store.links(page["url"])
        ]


# -------------------------------------------------------- the context as text

def format_pages(pages):
    return "\n\n".join(f"Source: {page['title']} - {page['url']}\n{page['text']}" for page in pages)


def format_entities(entities):
    """What the question is about, each thing with the score that linked it."""
    return ", ".join(f"{entity['name']} ({entity['score']:.2f})" for entity in entities)


def format_facts(facts):
    """The facts, grouped by the page they come from."""
    groups = {}
    for fact in facts:
        groups.setdefault((fact["title"], fact["url"]), []).append(f"- {fact['text']}")
    return "\n\n".join(f"Source: {title} - {url}\n" + "\n".join(lines) for (title, url), lines in groups.items())
