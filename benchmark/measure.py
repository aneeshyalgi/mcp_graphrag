"""Step 1 of the benchmark: everything that asks a model or takes minutes. Saves the outcome in benchmark/saved/.

  python benchmark/measure.py                  all parts (about 35 minutes, about $4.60)
  python benchmark/measure.py linking answers  only these parts

  linking     builds the graph without saved decisions: model calls, tokens, time
  thresholds  builds it with exact names only, without a threshold and with other
              thresholds, and compares every graph with the labelled names
  questions   searches for the 200 questions: the old page search, the new one,
              and the graph facts with names linked as before and as now
  links       asks for the links of the ten pages that have the most
  caching     sends five pages with the old prompt and with the new one
  answers     50 of the questions are answered with what the version before finds
              and with what the app finds now; the questions with a missed page
              are answered with and without the graph facts
  overview    asks for an overview of the ten things that are named on the most
              pages: without graph facts, with names linked as before, and as now
  all_pages   puts the whole help center (6,221 pages) into both stores
  mcp_server  sends the 200 questions to the MCP server, as Claude does, and compares
              what comes back with what the app finds
"""
import asyncio
import importlib.util
import statistics
import sys
import tempfile
import time
from pathlib import Path

import networkx
from common import HERE, SAVED, compare_with_labels, graph_numbers, load, save

from cache import read_json, write_json
from config import LINK_THRESHOLD, OPENAI_MODEL, OPENAI_REASONING_EFFORT
from data import load_corpus_documents, load_questions
from embeddings import EMBEDDING_CACHE_FILE, Embedder
from entity_linking import EntityLinker
from extraction import extract_triples
from graph_builder import GRAPH_FILE, build_graph, open_graph
from graph_store import GraphStore
from networkx_store import NetworkXStore, export
from prompt_cache import TokenCount
from retriever import MAX_FACTS, Retriever, format_facts, format_pages

TEMPORARY = Path(tempfile.gettempdir()) / "graphrag_benchmark"
THRESHOLDS = (None, 0.0, 0.5, 0.7, LINK_THRESHOLD, 0.95)
OLD_SUMMARY_LENGTH = 433  # characters, the median of the 22 page summaries in previous_version/


def build(name, threshold, link_file):
    documents = load_corpus_documents()
    triples, _, _ = extract_triples(documents)
    began = time.perf_counter()
    store, linker = build_graph(
        TEMPORARY / f"{name}.lbdb", documents, triples, Embedder(EMBEDDING_CACHE_FILE), threshold, link_file
    )
    return store, linker, round(time.perf_counter() - began, 1)


def linking():
    link_file = TEMPORARY / "no_decisions_yet.json"
    link_file.unlink(missing_ok=True)
    store, linker, seconds = build("first_build", LINK_THRESHOLD, link_file)
    save("linking", {"threshold": LINK_THRESHOLD, "seconds": seconds, "tokens": linker.tokens.as_dict(), "graph": store.counts()})
    store.close()


def thresholds():
    decisions, results = TEMPORARY / "decisions.json", []
    for threshold in THRESHOLDS:
        known = read_json(decisions, {})
        store, linker, seconds = build("threshold", threshold, decisions)
        write_json(decisions, {**known, **read_json(decisions, {})}, compact=True)
        outcome = compare_with_labels(store)
        results.append({"threshold": threshold, **graph_numbers(store), **{kind: len(names) for kind, names in outcome.items()}})
        print(results[-1], linker.tokens, f"{seconds} s")
        store.close()
    save("thresholds", results)


# ------------------------------------------------------------- 200 questions

def retriever_for(store, decisions):
    """The app's retriever, with the decisions about the questions saved in benchmark/saved/."""
    embed = Embedder(SAVED / "question_vectors.json")
    retriever = Retriever(store, embed)
    retriever.linker = EntityLinker(store, embed, cache_file=SAVED / f"{decisions}.json")
    return retriever


def previous_retriever():
    """The retriever.py of the version before."""
    path = Path(__file__).resolve().parent.parent / "previous_version" / "retriever.py"
    spec = importlib.util.spec_from_file_location("previous_retriever", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WordLinker:
    """How the version before linked a question: to at most four entities whose names share words with it."""

    def __init__(self, store):
        self.old = previous_retriever()
        self.graph = networkx.DiGraph()
        for entity in store.entities():
            self.graph.add_node(entity["id"], kind="entity", name=entity["name"])

    def link_question(self, question, vector):
        return [{"id": entity} for _, entity in self.old._find_seeds(self.graph, question)], False


def retriever_before(exact_store):
    """Names linked as before: on the pages if they are written the same, in a question by shared words."""
    retriever = Retriever(exact_store, Embedder(SAVED / "question_vectors.json"))
    retriever.linker = WordLinker(exact_store)
    return retriever


def pages_of(facts):
    return list(dict.fromkeys(fact["url"] for fact in facts))


def questions():
    all_questions = load_questions()
    results = [{"id": q["id"], "question": q["question"], "answer_pages": q["pages"]} for q in all_questions]
    embed = Embedder(SAVED / "question_vectors.json")
    vectors = embed([q["question"] for q in all_questions])
    store = open_graph()

    # The old page search: by words, and by meaning only if no page shares enough words. It was made
    # for short page summaries, so it gets the start of each page, as long as a typical old summary.
    old = previous_retriever()
    documents = [{**document, "summary": document["text"][:OLD_SUMMARY_LENGTH]} for document in load_corpus_documents()]
    for result, vector in zip(results, vectors):
        similarity = {page["url"]: page["similarity"] for page in store.similar_pages(vector, len(documents))}
        pages, found_by = old.find_pages(documents, result["question"], page_similarity=lambda _: similarity)
        result["old_pages"] = [page["url"] for page in pages]
        result["old_found_by"] = found_by  # "words" or "meaning"
        result["old_link_question"] = bool(old._tokens(result["question"]) & old._NAVIGATION_TERMS)

    exact_store, _, _ = build("exact_names", None, None)
    before, now = retriever_before(exact_store), retriever_for(store, "question_decisions")
    for result, vector in zip(results, vectors):
        context = now.search(result["question"])
        result["pages"] = [page["url"] for page in context.pages]
        result["entities"] = context.entities
        result["link_question"] = now.linker.link_question(result["question"], vector)[1]
        result["facts_from"] = pages_of(context.facts)
        result["facts_from_before"] = pages_of(before.search(result["question"]).facts)
    now.linker.save()
    print(now.linker.tokens)
    save("questions", results)
    exact_store.close()
    store.close()


def links():
    """Do all links of a page reach the model when a customer asks for them?"""
    store = open_graph()
    retriever = retriever_for(store, "link_question_decisions")
    pages = store.query(
        "MATCH (p:Page)-[link:LINKS_TO]->() RETURN p.url AS url, p.title AS title, count(link) AS links "
        "ORDER BY links DESC, url LIMIT 10"
    )
    results = []
    for page in pages:
        question = f'Which pages does the help page "{page["title"]}" link to?'
        context = retriever.search(question)
        arrived = sum(fact["url"] == page["url"] and "--LINKS_TO" in fact["text"] for fact in context.facts)
        results.append({"question": question, "links": page["links"], "arrived": arrived})
        print(results[-1])
    retriever.linker.save()
    save("links", results)
    store.close()


# ------------------------------------------------------------ prompt caching

def caching():
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    from config import llm
    from prompts import EXTRACTION_RULES, extract_prompt

    old_rules = EXTRACTION_RULES.replace("{", "{{").replace("}", "}}")
    chains = {
        "old": ChatPromptTemplate.from_template(old_rules + "\n\n{text}")
        | ChatOpenAI(model=OPENAI_MODEL, reasoning_effort=OPENAI_REASONING_EFFORT),
        "new": extract_prompt | llm,
    }
    result = {}
    for name, chain in chains.items():
        result[name] = []
        for document in load_corpus_documents()[:5]:
            tokens = TokenCount()
            tokens.add_chat(chain.invoke({"text": document["text"]}).usage_metadata)
            result[name].append(tokens.as_dict())
        print(name, [(call["input"], call["cached"]) for call in result[name]])
    save("caching", result)


# ------------------------------------------------------------------- answers

def ask(inputs):
    """Answer a list of prompts with the app's answer chain; returns ``(answers, tokens)``."""
    from rag import rag_chain

    answers, tokens = {}, TokenCount()
    for batch in (range(0, 1), range(1, len(inputs))):  # the first one alone, so the others can read the cache
        for index, response in rag_chain.batch_as_completed([inputs[i] for i in batch], {"max_concurrency": 8}):
            answers[batch[index]] = response.text
            tokens.add_chat(response.usage_metadata)
    return [answers[i] for i in range(len(inputs))], tokens


def prompt(pages, facts, question):
    return {
        "document_context": format_pages(pages),
        "graph_context": format_facts(facts) or "No graph facts from other pages found.",
        "question": question,
    }


def prompt_now(retriever, question, use_facts=True):
    context = retriever.search(question)
    return prompt(context.pages, context.facts if use_facts else [], question)


def answers():
    """The same prompt and model in all cases; only the pages and facts in the prompt differ."""
    exact_store, _, _ = build("exact_names", None, None)
    store = open_graph()
    before, now = retriever_before(exact_store), retriever_for(store, "question_decisions")
    documents = {document["url"]: document for document in load_corpus_documents()}

    def prompt_before(question):
        """The pages of the old page search, and the facts from other pages that the old linking reaches."""
        [vector] = before.embed([question["question"]])
        entities, _ = before.linker.link_question(question["question"], vector)
        facts = before._facts([entity["id"] for entity in entities], vector, set(question["old_pages"]))
        return prompt([documents[url] for url in question["old_pages"]], facts[:MAX_FACTS], question["question"])

    results = load("questions")
    sample = results[::4]
    missed = [q for q in results if not set(q["answer_pages"]) <= set(q["pages"])]
    texts, tokens = ask([prompt_now(now, q["question"]) for q in sample])
    texts_before, _ = ask([prompt_before(q) for q in sample])
    with_facts, _ = ask([prompt_now(now, q["question"]) for q in missed])
    without_facts, _ = ask([prompt_now(now, q["question"], use_facts=False) for q in missed])
    save(
        "answers",
        {
            "tokens": tokens.as_dict(),
            "sample": [{"id": q["id"], "answer": a, "answer_before": b} for q, a, b in zip(sample, texts, texts_before)],
            "missed_page": [
                {"id": q["id"], "with_facts": a, "without_facts": b} for q, a, b in zip(missed, with_facts, without_facts)
            ],
        },
    )
    print(tokens)
    exact_store.close()
    store.close()


# One question for every thing that is named on ten or more pages, apart from "Wix" itself.
OVERVIEW_QUESTIONS = (
    "What can I do in my site's dashboard?",
    "What can I do in the Wix Editor?",
    "What can I do with Wix Stores?",
    "What can I do with Wix Payments?",
    "What can I do in the Wix app?",
    "What can I do with Wix Bookings?",
    "What can I do with a Premium plan?",
    "What can I do with the CMS?",
    "What can I do in the Accept Payments tab?",
    "What should I know about accepting payments?",
)


def overview():
    """Questions whose answer is spread over many pages, asked in three ways."""
    exact_store, _, _ = build("exact_names", None, None)
    store = open_graph()
    before, now = retriever_before(exact_store), retriever_for(store, "overview_decisions")
    results = [{"question": question} for question in OVERVIEW_QUESTIONS]
    for kind, retriever in (("no_facts", now), ("before", before), ("now", now)):
        texts, _ = ask([prompt_now(retriever, question, kind != "no_facts") for question in OVERVIEW_QUESTIONS])
        for result, text in zip(results, texts):
            context = retriever.search(result["question"])
            facts = context.facts if kind != "no_facts" else []
            result[kind] = {
                "answer": text,
                "pages": [page["url"] for page in context.pages],
                "facts": len(facts),
                "facts_from": pages_of(facts),
            }
    now.linker.save()

    # How much of the gain comes from linking the question alone? The names on the pages stay apart here.
    question_only = retriever_for(exact_store, "overview_decisions_exact_names")
    for result in results:
        result["question_only"] = {"facts_from": pages_of(question_only.search(result["question"]).facts)}
    question_only.linker.save()
    save("overview", results)
    exact_store.close()
    store.close()


# ------------------------------------------------------ the whole help center

def median_seconds(action, repeats=5):
    times = []
    for _ in range(repeats):
        began = time.perf_counter()
        action()
        times.append(time.perf_counter() - began)
    return round(statistics.median(times), 4)


def all_pages():
    documents = load_corpus_documents(all_pages=True)
    embed, vectors = Embedder(TEMPORARY / "all_page_vectors.json"), []
    for start in range(0, len(documents), 500):
        vectors += embed([document["text"] for document in documents[start:start + 500]])
        print(f"{len(vectors)} pages embedded")
    path = TEMPORARY / "all_pages.lbdb"
    began = time.perf_counter()
    store = GraphStore.create(path)
    store.add_pages(documents, vectors)
    export(store, TEMPORARY / "all_pages.json")
    store.close()
    result = {"pages": len(documents), "build_seconds": round(time.perf_counter() - began, 1), "megabytes": round(path.stat().st_size / 1e6)}

    all_questions = load_questions()
    question_vectors = Embedder(SAVED / "question_vectors.json")([q["question"] for q in all_questions])
    result["start_ladybugdb"] = median_seconds(lambda: GraphStore(path).close())
    result["start_networkx"] = median_seconds(lambda: NetworkXStore(TEMPORARY / "all_pages.json"), repeats=3)
    store, networkx_store = GraphStore(path), NetworkXStore(TEMPORARY / "all_pages.json")
    found = [[page["url"] for page in store.similar_pages(vector, 4)] for vector in question_vectors]
    result["right_page_first"] = sum(pages[0] in q["pages"] for q, pages in zip(all_questions, found))
    result["right_page_found"] = sum(bool(set(q["pages"]) & set(pages)) for q, pages in zip(all_questions, found))
    few = question_vectors[:20]
    result["search_ladybugdb"] = median_seconds(lambda: [store.similar_pages(v, 4) for v in few], repeats=3) / len(few)
    result["search_networkx"] = median_seconds(lambda: [networkx_store.similar_pages(v, 4) for v in few], repeats=1) / len(few)
    result["same_pages"] = sum(
        [page["url"] for page in networkx_store.similar_pages(vector, 4)] == pages for vector, pages in zip(few, found)
    )
    store.close()
    print(result)
    save("all_pages", result)


# ------------------------------------------------------------ the MCP server

async def call_mcp_server(questions):
    """Start the server the way Claude does and send it the questions; returns ``(results, seconds)``."""
    from mcp import Client, StdioServerParameters

    server = StdioServerParameters(command=sys.executable, args=[str(HERE.parent / "mcp_server.py")])
    calls = {"search_pages": questions, "look_up_facts": questions, "ask_question": questions[::40]}
    results, seconds = {tool: [] for tool in calls}, {tool: [] for tool in ("connect", *calls)}
    for _ in range(5):
        began = time.perf_counter()
        async with Client(server):
            seconds["connect"].append(time.perf_counter() - began)
    async with Client(server) as client:
        await client.call_tool("search_pages", {"question": "Is everything loaded?"})
        for tool, tool_questions in calls.items():
            for question in tool_questions:
                began = time.perf_counter()
                result = await client.call_tool(tool, {"question": question})
                seconds[tool].append(time.perf_counter() - began)
                results[tool].append("" if result.is_error else result.content[0].text)
    return results, seconds


def mcp_server():
    """Compares with the app as it runs. The saved question vectors were made 100 at a time, which changes
    their last digits, so with them four questions would get another page or another order."""
    all_questions = [q["question"] for q in load_questions()]
    results, seconds = asyncio.run(call_mcp_server(all_questions))
    store = open_graph()
    app = Retriever(store, Embedder())
    same_pages, all_facts = [], []
    for question, pages, facts in zip(all_questions, results["search_pages"], results["look_up_facts"]):
        context = app.search(question)
        same_pages.append(pages == format_pages(context.pages))
        all_facts.append(all(fact["text"].split(". Evidence:")[0] in facts for fact in context.facts))
    store.close()
    result = {
        "questions": len(all_questions),
        "calls": sum(len(texts) for texts in results.values()),
        "failed_calls": sum(not text for texts in results.values() for text in texts),
        "same_pages": sum(same_pages),
        "all_facts": sum(all_facts),
        "facts_missing_for": [question for question, complete in zip(all_questions, all_facts) if not complete],
        "seconds": {name: round(statistics.median(times), 2) for name, times in seconds.items()},
    }
    print(result)
    save("mcp_server", result)


PARTS = {
    part.__name__: part
    for part in (linking, thresholds, questions, links, caching, answers, overview, all_pages, mcp_server)
}

if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    TEMPORARY.mkdir(exist_ok=True)
    SAVED.mkdir(exist_ok=True)
    for name in sys.argv[1:] or PARTS:
        print(f"\n=== {name}")
        PARTS[name]()
