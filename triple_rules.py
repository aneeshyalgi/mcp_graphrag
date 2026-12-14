"""The rules a fact must follow: which entity types and relations there are, and which fit together."""
import re
import unicodedata

ENTITY_TYPES = (
    "Product",
    "Feature",
    "Plan",
    "Organization",
    "Role",
    "Task",
    "Concept",
)

RELATIONS = (
    "IS_A",
    "PART_OF",
    "MANAGED_IN",
    "REQUIRES",
    "SUPPORTS",
    "DOES_NOT_SUPPORT",
    "OFFERS",
    "INTEGRATES_WITH",
    "USED_BY",
    "AFFECTS",
    "RELATED_TO",
)

# Relationship rules, checked on every extracted triple (prompts.py tells the
# model the same rules). Entity types a relation needs: (head types, tail
# types); None means any type.
_PROVIDERS = ("Product", "Feature", "Plan", "Organization")
RELATION_TYPES = {
    "PART_OF": (None, ("Product", "Feature", "Plan", "Concept")),
    "MANAGED_IN": (None, ("Product", "Feature")),
    "SUPPORTS": (_PROVIDERS, None),
    "DOES_NOT_SUPPORT": (_PROVIDERS, None),
    "OFFERS": (("Product", "Plan", "Organization"), None),
    "INTEGRATES_WITH": (("Product", "Feature", "Organization"), ("Product", "Feature", "Organization")),
    "USED_BY": (None, ("Role", "Organization")),
}
# A triple is about the help article itself, not what it explains, when an
# entity is the article or the quote talks about the article.
_ARTICLE_ENTITY = re.compile(r"^(?:(?:this|the|help) )?(?:article|guide|table of contents)$", re.IGNORECASE)
_ARTICLE_QUOTE = re.compile(r"\b(?:in )?th(?:is|ese) articles?\b", re.IGNORECASE)
_MAX_NAME_WORDS = 8


# ------------------------------------------------------------- triple rules

def plain_text(value):
    """Lower case, single spaces and simple quotes, for comparing texts."""
    value = unicodedata.normalize("NFKC", value).casefold()
    value = value.translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-", 0x2014: "-"})
    return " ".join(value.split())


def _triple_error(triple, source_text=None, check_rules=True):
    if not isinstance(triple, dict):
        return "is not an object"

    for field in ("head", "relation", "tail", "head_type", "tail_type", "evidence"):
        if not isinstance(triple.get(field), str) or not triple[field].strip():
            return f"has an invalid {field!r}"

    if triple["head_type"] not in ENTITY_TYPES:
        return f"has unsupported head_type {triple['head_type']!r}"
    if triple["tail_type"] not in ENTITY_TYPES:
        return f"has unsupported tail_type {triple['tail_type']!r}"
    if triple["relation"] not in RELATIONS:
        return f"has unsupported relation {triple['relation']!r}"
    if source_text is not None and plain_text(triple["evidence"]) not in plain_text(source_text):
        return "evidence is not an exact quote"
    return rule_problem(triple) if check_rules else None


def rule_problem(triple):
    """Return the relationship rule a well-formed triple breaks, or None.

    The rules: a fact is about what the article explains, not the article
    itself; its entities are names, not sentences; it does not link an entity
    to itself; and its relation fits the types of its head and tail
    (RELATION_TYPES).
    """
    head, tail = triple["head"].strip(), triple["tail"].strip()
    if _ARTICLE_ENTITY.search(head) or _ARTICLE_ENTITY.search(tail) or _ARTICLE_QUOTE.search(triple["evidence"]):
        return "is about the article instead of what it explains"
    if max(len(head.split()), len(tail.split())) > _MAX_NAME_WORDS:
        return "uses a sentence as an entity"
    if plain_text(head) == plain_text(tail):
        return "links an entity to itself"

    head_types, tail_types = RELATION_TYPES.get(triple["relation"], (None, None))
    if head_types and triple["head_type"] not in head_types:
        return f"{triple['relation']} needs a head of type {' or '.join(head_types)}"
    if tail_types and triple["tail_type"] not in tail_types:
        return f"{triple['relation']} needs a tail of type {' or '.join(tail_types)}"
    return None


def filter_valid_triples(triples, source_text=None, check_rules=True):
    """Return (valid_triples, rejection_reasons) instead of raising on bad model output.

    With check_rules=False only the format and the exact quote are checked,
    not the relationship rules.
    """
    if not isinstance(triples, list):
        return [], ["model output was not a JSON list"]

    valid, rejected = [], []
    for index, triple in enumerate(triples, start=1):
        error = _triple_error(triple, source_text, check_rules)
        if error:
            rejected.append(f"triple {index} {error}")
        else:
            valid.append(triple)
    return valid, rejected
