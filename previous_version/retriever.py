import re
from collections import deque, namedtuple


# The app's retrieval settings.
MAX_DOCUMENTS = 4  # page summaries per question
MAX_DEPTH = 3  # hops the graph walk goes out from its start nodes
MAX_FACTS = 25  # graph facts per question
# A page counts as close in meaning to a question from this embedding
# similarity on. The right pages for reworded questions score about 0.33 or
# more; unrelated questions ("What is the capital of France?") score at most
# about 0.15 with any page.
MIN_MEANING_SIMILARITY = 0.25

_STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "do",
    "does", "for", "from", "give", "how", "i", "in", "is", "it", "me", "of",
    "on", "or", "please", "tell", "that", "the", "their", "these", "this",
    "to", "what", "which", "who", "with", "would",
}
_NAVIGATION_TERMS = {
    "hyperlink", "hyperlinks", "link", "linked", "links", "navigate",
    "navigation", "url", "urls", "webpage", "webpages",
}
_MAX_SEEDS = 4
_EDGE_PRIORITY = {
    "semantic": 0,
    "mention": 1,
    "link": 2,
    "structure": 3,
}

# One graph fact: its sort keys, where it comes from, its text, and for link
# facts the (page, target) pair the link reserve uses.
_Fact = namedtuple("_Fact", "page_rank priority depth source_title source_url text link")


def _tokens(text):
    return {
        token
        for token in re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)
        if token not in _STOP_WORDS
    }


def _node_aliases(attributes):
    aliases = set(attributes.get("aliases", ()))
    for field in ("name", "title", "summary"):
        value = attributes.get(field)
        if isinstance(value, str) and value:
            aliases.add(value)
    return aliases


def _candidate_score(query, query_tokens, attributes):
    best = 0.0
    for alias in _node_aliases(attributes):
        normalized_alias = re.sub(r"\s+", " ", alias.casefold()).strip()
        alias_tokens = _tokens(alias)
        if not alias_tokens:
            continue
        if len(alias_tokens) > 1 and normalized_alias in query:
            best = max(best, 5.0 + min(len(alias_tokens), 8) * 0.1)
            continue

        overlap = len(query_tokens & alias_tokens)
        if overlap:
            coverage = overlap / len(alias_tokens)
            query_coverage = overlap / len(query_tokens)
            best = max(best, coverage + query_coverage * 0.5)

    return best


# ------------------------------------------------------------- page search

def _pages_by_words(documents, question, max_documents):
    """Pages whose title, summary or breadcrumbs share enough words with the question."""
    query = re.sub(r"\s+", " ", question.casefold()).strip()
    query_tokens = _tokens(question)
    if not query_tokens or max_documents <= 0:
        return []

    scored_documents = []
    for document in documents:
        title = document.get("title", "")
        summary = document.get("summary", "")
        breadcrumbs = document.get("breadcrumbs") or ()
        title_tokens = _tokens(title)
        summary_tokens = _tokens(summary)
        breadcrumb_tokens = _tokens(" ".join(breadcrumbs))

        title_overlap = len(query_tokens & title_tokens)
        summary_overlap = len(query_tokens & summary_tokens)
        breadcrumb_overlap = len(query_tokens & breadcrumb_tokens)
        if not (title_overlap or summary_overlap or breadcrumb_overlap):
            continue

        score = (
            5 * title_overlap / len(query_tokens)
            + 4 * summary_overlap / len(query_tokens)
            + 1.5 * breadcrumb_overlap / len(query_tokens)
        )
        normalized_title = re.sub(r"\s*\|\s*ey fabric\s*$", "", title.casefold()).strip()
        normalized_title = re.sub(r"\s+page$", "", normalized_title).strip()
        exact_title_match = bool(normalized_title and normalized_title in query)
        if not exact_title_match and max(
            title_overlap,
            summary_overlap,
            breadcrumb_overlap,
        ) / len(query_tokens) < 0.5:
            continue
        if exact_title_match:
            score += 2 + 2 * len(title_tokens)

        scored_documents.append((score, title, document))

    scored_documents.sort(key=lambda item: (-item[0], item[1].casefold()))
    return [document for _, _, document in scored_documents[:max_documents]]


def find_pages(documents, question, max_documents=MAX_DOCUMENTS, page_similarity=None):
    """Return ``(pages, found_by)``: the pages that best match the question, best first.

    Pages that share enough words with the question are used first, exactly
    as before (``found_by`` is "words"). If no page does and
    ``page_similarity`` is given (a function from a question to
    {page url: similarity}, see embeddings.PageMatcher), the pages closest in
    meaning are used instead (``found_by`` is "meaning"): up to
    ``max_documents``, each with a similarity of at least MIN_MEANING_SIMILARITY.
    ``found_by`` is None when no page is found.
    """
    pages = _pages_by_words(documents, question, max_documents)
    if pages:
        return pages, "words"
    if page_similarity is None or max_documents <= 0:
        return [], None

    similarity = page_similarity(question)
    ranked = sorted(
        documents,
        key=lambda document: (-similarity.get(document["url"], 0.0), document["title"].casefold()),
    )
    pages = [
        document
        for document in ranked
        if similarity.get(document["url"], 0.0) >= MIN_MEANING_SIMILARITY
    ][:max_documents]
    return pages, "meaning" if pages else None


def format_document_context(pages):
    return "\n\n".join(
        f"Source: {document['title']} - {document['url']}\n"
        f"Corpus summary: {document['summary']}"
        for document in pages
    )


def retrieve_document_context(documents, question, max_documents=MAX_DOCUMENTS, page_similarity=None):
    pages, _ = find_pages(documents, question, max_documents, page_similarity)
    return format_document_context(pages)


# ------------------------------------------------------------- graph walk

def _find_seeds(graph, question):
    normalized_question = re.sub(r"\s+", " ", question.casefold()).strip()
    query_tokens = _tokens(question)
    if not query_tokens:
        return []

    exact_matches = {}
    scored_nodes = []
    for node_id, attributes in graph.nodes(data=True):
        if attributes.get("kind") not in {"document", "entity", "resource"}:
            continue
        aliases = _node_aliases(attributes)
        for alias in aliases:
            normalized_alias = re.sub(r"\s+", " ", alias.casefold()).strip()
            alias_tokens = _tokens(alias)
            if (
                alias_tokens
                and len(alias_tokens) <= 8
                and normalized_alias in normalized_question
            ):
                exact_matches.setdefault(node_id, []).append(alias_tokens)
        score = _candidate_score(normalized_question, query_tokens, attributes)
        if score >= 0.3:
            scored_nodes.append((score, node_id))

    if exact_matches:
        matched_token_sets = [
            frozenset(tokens)
            for matches in exact_matches.values()
            for tokens in matches
        ]
        specific_matches = {}
        for node_id, matches in exact_matches.items():
            specific_token_counts = [
                len(tokens)
                for tokens in matches
                if not any(
                    set(tokens) < other
                    for other in matched_token_sets
                )
            ]
            if specific_token_counts:
                specificity = max(specific_token_counts)
                specific_matches[node_id] = 5.0 + min(specificity, 8) * 0.1
        return sorted(
            ((score, node_id) for node_id, score in specific_matches.items()),
            key=lambda item: (-item[0], str(item[1])),
        )[:_MAX_SEEDS]

    scored_nodes.sort(key=lambda item: (-item[0], str(item[1])))
    return scored_nodes[:_MAX_SEEDS]


def _edge_display(graph, source, target, attributes):
    source_name = graph.nodes[source].get("name", str(source))
    target_name = graph.nodes[target].get("name", str(target))
    relation = attributes["relation"]
    link_text = attributes.get("link_text")
    if link_text:
        relation = f"{relation} ({link_text})"

    fact = f"{source_name} --{relation}--> {target_name}"
    evidence = attributes.get("evidence")
    if evidence:
        fact += f'. Evidence: "{evidence}"'

    target_url = attributes.get("target_url")
    if target_url:
        fact += f" [Target: {target_url}]"

    return fact


def _incident_edges(graph, node):
    edges = list(graph.out_edges(node, keys=True, data=True))
    edges.extend(graph.in_edges(node, keys=True, data=True))
    return sorted(
        edges,
        key=lambda edge: (
            _EDGE_PRIORITY.get(edge[3].get("kind"), 9),
            edge[3].get("relation", ""),
            str(edge[0]),
            str(edge[1]),
            str(edge[2]),
        ),
    )


def _is_navigation_hub(graph, node):
    attributes = graph.nodes[node]
    if attributes.get("kind") == "section":
        return graph.degree(node) > 10
    return (
        attributes.get("kind") == "document"
        and graph.degree(node) > 20
        and _tokens(attributes.get("title", "")) <= {"ey", "fabric", "documentation"}
    )


def _select_with_link_reserve(facts, visited_depth, max_facts):
    """Choose facts for a link question so other facts cannot crowd out links.

    The page(s) with links that are closest to the question in the graph walk
    (usually the page it names) get their facts first: links on that page,
    then links pointing to it. The remaining slots are filled in the normal
    order. ``facts`` must already be sorted in the normal order.
    """
    page_depths = {
        fact.link[0]: visited_depth[fact.link[0]]
        for fact in facts
        if fact.link and fact.link[0] in visited_depth
    }
    if not page_depths:
        return facts[:max_facts]
    nearest = min(page_depths.values())
    nearest_pages = {page for page, depth in page_depths.items() if depth == nearest}

    links_on_page, links_to_page, other_facts = [], [], []
    for fact in facts:
        if fact.link and fact.link[0] in nearest_pages:
            links_on_page.append(fact)
        elif fact.link and fact.link[1] in nearest_pages:
            links_to_page.append(fact)
        else:
            other_facts.append(fact)

    reserved = (links_on_page + links_to_page)[:max_facts]
    return reserved + other_facts[: max_facts - len(reserved)]


def retrieve_graph_context(
    graph,
    question,
    max_depth=MAX_DEPTH,
    max_facts=MAX_FACTS,
    reserve_link_facts=True,
    question_pages=(),
    start_pages=(),
    rank_by_source_page=True,
):
    """Return up to ``max_facts`` graph facts for ``question``, grouped by source.

    The walk starts from the nodes the question names, plus the pages in
    ``start_pages`` (page URLs). Facts are normally ranked semantic first, then
    links, then structure, then by hops from the start. With
    ``rank_by_source_page``, facts from ``question_pages`` (the pages that best
    match the question, best first) come before facts from other pages, so
    facts from other pages cannot crowd them out. When the question asks
    about links and ``reserve_link_facts`` is true, the links of the
    best-matching page are placed first so they are not crowded out.
    """
    if max_depth < 0 or max_facts <= 0:
        return ""

    question_tokens = _tokens(question)
    include_hub_navigation = bool(question_tokens & _NAVIGATION_TERMS)
    seed_nodes = {node_id for _, node_id in _find_seeds(graph, question)}
    for url in start_pages:
        node_id = f"document:{url}"
        if node_id in graph and (
            include_hub_navigation or not _is_navigation_hub(graph, node_id)
        ):
            seed_nodes.add(node_id)
    if not seed_nodes:
        return ""

    page_rank = (
        {url: rank for rank, url in enumerate(question_pages)}
        if rank_by_source_page
        else {}
    )
    queue = deque((node_id, 0) for node_id in sorted(seed_nodes))
    visited_depth = {node_id: 0 for node_id in seed_nodes}
    seen_edges = set()
    facts = []
    edge_count = 0

    while queue:
        node, depth = queue.popleft()
        for source, target, key, attributes in _incident_edges(graph, node):
            edge_id = (source, target, key)
            if edge_id in seen_edges:
                continue
            seen_edges.add(edge_id)
            edge_count += 1
            if edge_count > max_facts * 20:
                queue.clear()
                break

            is_hub = _is_navigation_hub(graph, node)
            is_resource_seed_edge = any(
                endpoint in seed_nodes and graph.nodes[endpoint].get("kind") == "resource"
                for endpoint in (source, target)
            )
            if (
                attributes.get("kind") == "link"
                and not include_hub_navigation
                and not is_resource_seed_edge
            ):
                continue

            kind = attributes.get("kind")
            if kind != "mention":
                priority = _EDGE_PRIORITY.get(kind, 9)
                if is_hub and kind == "link":
                    priority += 1
                source_url = attributes.get("source_url")
                source_title = attributes.get("source_title")
                if source_url and not source_title:
                    source_node_id = f"document:{source_url}"
                    source_node = (
                        graph.nodes[source_node_id]
                        if source_node_id in graph
                        else {}
                    )
                    source_title = source_node.get("title")
                facts.append(
                    _Fact(
                        page_rank=page_rank.get(source_url, len(page_rank)),
                        priority=priority,
                        depth=depth,
                        source_title=source_title or "Unknown source",
                        source_url=source_url or "",
                        text=_edge_display(graph, source, target, attributes),
                        link=(source, target) if kind == "link" else None,
                    )
                )

            other = target if source == node else source
            next_depth = depth + 1
            if next_depth > max_depth or other in visited_depth:
                continue
            if attributes.get("kind") == "link" and not include_hub_navigation:
                continue
            if _is_navigation_hub(graph, other) and not include_hub_navigation:
                continue

            visited_depth[other] = next_depth
            queue.append((other, next_depth))

    facts.sort(key=lambda fact: (fact.page_rank, fact.priority, fact.depth, fact.text))
    if reserve_link_facts and include_hub_navigation:
        selected_facts = _select_with_link_reserve(facts, visited_depth, max_facts)
    else:
        selected_facts = facts[:max_facts]

    grouped_facts = {}
    for fact in selected_facts:
        grouped_facts.setdefault((fact.source_title, fact.source_url), []).append(fact.text)

    return "\n\n".join(
        f"Source: {source_title}{f' - {source_url}' if source_url else ''}\n"
        + "\n".join(f"- {fact}" for fact in source_facts)
        for (source_title, source_url), source_facts in grouped_facts.items()
    )


# ------------------------------------------------------------- both channels

def retrieve_context(
    documents,
    graph,
    question,
    page_similarity=None,
    use_embeddings=True,
    rank_by_source_page=True,
    reserve_link_facts=True,
):
    """The app's retrieval for one question: ``(document_context, graph_context)``.

    The page search finds the question's pages: by words, or by meaning when
    no page shares enough words with the question (``page_similarity``, see
    embeddings.PageMatcher). Their summaries are the document context. The
    graph walk also starts from pages found by meaning, and graph facts from
    the question's pages come first. Each switch turns one improvement off,
    so the benchmarks can compare before and after on the same graph.
    """
    pages, found_by = find_pages(
        documents,
        question,
        page_similarity=page_similarity if use_embeddings else None,
    )
    urls = [page["url"] for page in pages]
    graph_context = retrieve_graph_context(
        graph,
        question,
        reserve_link_facts=reserve_link_facts,
        question_pages=urls,
        start_pages=urls if found_by == "meaning" else (),
        rank_by_source_page=rank_by_source_page,
    )
    return format_document_context(pages), graph_context
