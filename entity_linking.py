"""Entity linking: different names for the same thing become one entity.

Help pages call the same thing by different names, such as "CMS", "Wix CMS" and
"Content Management System (CMS)". If every name were its own entity, the facts
about it would stay apart. So each name is linked in two steps:

  search    finds the known entities that could be meant: the closest ones in
            meaning (LadybugDB compares the embeddings) and the ones that
            share the rarest words with the name.
  decision  asks OpenAI's Decisions API one yes/no question per candidate: is
            this the same thing? The API is made for decisions like this, as
            TypeSafe's Jev is: a small, fast model that writes no text and
            answers with a probability, the score of the link.

A name is linked to the candidate with the highest score if that score reaches
LINK_THRESHOLD (config.py). Otherwise it becomes a new entity, because a wrong
link mixes the facts of two things, while a missed link only leaves a second
entity. The graph keeps the score of every link. Names that are written the
same are linked without asking.

A customer's question is linked to the entities it asks about in the same way.
One more yes/no question in that request tells whether the customer wants links.
"""
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from cache import CACHE_DIR, fingerprint, read_json, write_json
from config import LINK_THRESHOLD, OPENAI_DECISION_MODEL, QUESTION_THRESHOLD
from prompt_cache import CACHE_OPTIONS, TokenCount, cached_decision_input
from prompts import LINKING_RULES
from triple_rules import plain_text

LINK_CACHE_FILE = CACHE_DIR / "links.json"
_CANDIDATES = 4  # per name and search: closest in meaning, most shared words
_QUESTION_CANDIDATES = 10  # the same for a customer's question
_ASKS_FOR_LINKS = (
    "The customer asks for links: which pages a help page links to or is linked from, or the address of a help page."
)
_PARALLEL_CALLS = 12
_FILLER_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "s", "the", "to", "with", "your"}


class EntityLinker:
    """Links names and questions to the entities of a graph store.

    ``threshold`` is the lowest score that links a name; with None, only names
    that are written the same are linked and the model is not asked. Decisions
    are saved in ``cache_file``, so building the graph again asks only about
    what changed.
    """

    def __init__(self, store, embed, threshold=LINK_THRESHOLD, cache_file=None):
        self.store = store
        self.embed = embed
        self.threshold = threshold
        self.tokens = TokenCount()
        self._client = OpenAI()
        self._cache_file = cache_file
        self._saved = read_json(cache_file, {}) if cache_file else {}
        self._used = {}
        self._entities = {}  # id: {"name", "type", "page", "quote"}
        self._words = _WordSearch()
        for entity in store.entities():
            self._remember(entity["id"], entity, entity["aliases"])

    # ---------------------------------------------------- names on a page

    def link_page(self, document, facts):
        """Link the names in a page's facts; returns ``{plain name: entity id}``.

        New entities and the page's mentions are added to the graph.
        """
        names = {}
        for fact in facts:
            for side in ("head", "tail"):
                names.setdefault(
                    plain_text(fact[side]),
                    {"name": fact[side].strip(), "type": fact[f"{side}_type"], "quote": fact["evidence"]},
                )
        links = {key: (key, 1.0) for key in names if key in self._entities}  # the very same name
        others = {key: name for key, name in names.items() if key not in links}
        vectors = dict(zip(others, self.embed([name["name"] for name in others.values()]))) if others else {}
        if self.threshold is not None:
            links.update(self._decide_names(document, others, vectors, taken=set(links)))

        new = [
            {"id": key, "embedding": vectors[key], "page": document["title"], **name}
            for key, name in others.items()
            if key not in links
        ]
        self.store.add_entities(new)
        for entity in new:
            self._remember(entity["id"], entity, [entity["name"]])
            links[entity["id"]] = (entity["id"], 1.0)
        self.store.add_mentions(
            [
                {"url": document["url"], "entity": entity, "name": names[key]["name"], "score": score}
                for key, (entity, score) in links.items()
            ]
        )
        for key, (entity, _) in links.items():
            self._words.add(entity, names[key]["name"])
        return {key: entity for key, (entity, _) in links.items()}

    def _decide_names(self, document, names, vectors, taken):
        """The names that mean a known entity: ``{plain name: (entity id, score)}``.

        Each name is a request of its own, so its scores do not depend on the
        other names. A page uses one name per thing (the extraction rules ask
        for it), so an entity gets one name at most: the one with the best
        score. ``taken`` are the entities that already have theirs.
        """
        candidates = {key: self._candidates(name["name"], vectors[key], _CANDIDATES) for key, name in names.items()}
        requests = [
            (
                f'Help page: "{document["title"]}"\n\n'
                f'Name on this page:\n- "{name["name"]}" ({name["type"]}): "{name["quote"]}"\n\n'
                f"{self._describe(candidates[key])}",
                [
                    f'The name "{name["name"]}" on this page and the known entity "{self._entities[entity]["name"]}" are the same thing.'
                    for entity in candidates[key]
                ],
            )
            for key, name in names.items()
        ]
        pairs = [
            (score, key, entity)
            for key, scores in zip(names, self._ask(requests))
            for entity, score in zip(candidates[key], scores)
            if score >= self.threshold
        ]
        links, taken = {}, set(taken)
        for score, key, entity in sorted(pairs, key=lambda pair: (-pair[0], *pair[1:])):
            if key not in links and entity not in taken:
                links[key] = (entity, score)
                taken.add(entity)
        return links

    # ------------------------------------------------- a customer's question

    def link_question(self, question, vector, limit=5):
        """What a question asks about: ``(entities, asks_for_links)``.

        The entities are ``{"id", "name", "score"}``, best first.
        """
        entities = self._candidates(question, vector, _QUESTION_CANDIDATES)
        names = [self._entities[entity]["name"] for entity in entities]
        statements = [f'The customer asks about the known entity "{name}".' for name in names] + [_ASKS_FOR_LINKS]
        [[*scores, links_score]] = self._ask(
            [(f'Customer question: "{question}"\n\n{self._describe(entities)}', statements)]
        )
        linked = [
            {"id": entity, "name": name, "score": score}
            for entity, name, score in zip(entities, names, scores)
            if score >= QUESTION_THRESHOLD
        ]
        linked.sort(key=lambda entity: -entity["score"])
        return linked[:limit], links_score >= QUESTION_THRESHOLD

    # ------------------------------------------------------ search and decision

    def _candidates(self, text, vector, limit):
        by_meaning = [entity["id"] for entity in self.store.similar_entities(vector, limit)]
        return list(dict.fromkeys(by_meaning + self._words.search(text, limit)))

    def _describe(self, entities):
        """The entities' part of a request: what each one is and where it was found."""
        lines = []
        for entity in entities:
            known = self._entities[entity]
            lines.append(f'- "{known["name"]}" ({known["type"]}), from the page "{known["page"]}": "{known["quote"]}"')
        return "Known entities:\n" + "\n".join(lines)

    def _ask(self, requests):
        """The scores for each request ``(text, statements)``: how likely each statement is true.

        Saved decisions are used again; the rest is asked several requests at a time.
        """
        keys = [fingerprint(OPENAI_DECISION_MODEL, LINKING_RULES, text, *statements) for text, statements in requests]
        to_ask = {key: request for key, request in zip(keys, requests) if request[1] and key not in self._saved}
        with ThreadPoolExecutor(_PARALLEL_CALLS) as pool:
            for key, decision in zip(to_ask, pool.map(self._decide, to_ask.values())):
                self.tokens.add_decision(decision.usage)
                # A statement the model refuses to judge has no probability: no link.
                self._saved[key] = [round(getattr(answer, "probability", 0.0), 4) for answer in decision.answers]
        self._used.update((key, self._saved[key]) for key in keys if key in self._saved)
        return [self._saved.get(key, []) for key in keys]

    def _decide(self, request):
        text, statements = request
        return self._client.decisions.create(
            model=OPENAI_DECISION_MODEL,
            input=cached_decision_input(LINKING_RULES, text),
            questions=[{"type": "predicate", "instructions": statement} for statement in statements],
            prompt_cache_options=CACHE_OPTIONS,
        )

    def save(self):
        """Keep the decisions of this run for the next one."""
        if self._cache_file:
            write_json(self._cache_file, self._used, compact=True)

    def _remember(self, entity_id, entity, names):
        self._entities[entity_id] = {field: entity[field] for field in ("name", "type", "page", "quote")}
        for name in names:
            self._words.add(entity_id, name)


class _WordSearch:
    """Finds the entities whose names share the rarest words with a text."""

    def __init__(self):
        self._names = {}  # (entity, name): its words
        self._with_word = defaultdict(set)  # word: the (entity, name) pairs that have it

    def add(self, entity, name):
        words = _words(name)
        self._names[(entity, name)] = words
        for word in words:
            self._with_word[word].add((entity, name))

    def search(self, text, limit):
        """Entities by the share of words in common; a rare word counts more."""
        words = _words(text)
        rarity = {}

        def weight(found):
            for word in found:
                if word not in rarity:
                    rarity[word] = math.log(1 + len(self._names) / (1 + len(self._with_word.get(word, ()))))
            return math.fsum(rarity[word] for word in found)

        best = defaultdict(float)
        for pair in set().union(*(self._with_word.get(word, ()) for word in words)):
            shared = weight(words & self._names[pair]) / weight(words | self._names[pair])
            best[pair[0]] = max(best[pair[0]], shared)
        return sorted(best, key=lambda entity: (-best[entity], entity))[:limit]


def _words(text):
    """The words of a text without filler words and endings: "Seat Maps" and "seat map" match."""
    words = set()
    for word in re.findall(r"[^\W_]+", plain_text(text)):
        if word in _FILLER_WORDS:
            continue
        for ending in ("ing", "ies", "es", "s", "ed", "e"):
            if word.endswith(ending) and len(word) - len(ending) >= 3:
                word = word[: -len(ending)]
                break
        words.add(word)
    return words
