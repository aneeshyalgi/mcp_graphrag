"""Step 2 of the benchmark: six checks, each with a plain count.

  Check 1  LadybugDB: does it return the same as NetworkX, and what does a start cost?
  Check 2  Entity linking: do different names for the same thing become one entity?
  Check 3  Threshold: what does the lowest score for a link change?
  Check 4  Prompt caching: how many tokens come from the cache, and what does that save?
  Check 5  Customer questions: do the right pages reach the model, and does the answer cite them?
  Check 6  MCP server: does Claude get what the app finds?

Reads what measure.py saved and the app's graph, so it needs no model call (about a minute).
Writes RESULTS.md and answers.md.

  python benchmark/run_benchmark.py
"""
import re
import sys
import tempfile
from datetime import date
from pathlib import Path

from common import HERE, LABELS_FILE, SAVED, compare_with_labels, graph_numbers, load

from cache import read_json
from config import LINK_THRESHOLD, OPENAI_DECISION_MODEL, OPENAI_EMBEDDING_MODEL, OPENAI_MODEL, QUESTION_THRESHOLD
from data import load_questions
from embeddings import Embedder
from entity_linking import LINK_CACHE_FILE, EntityLinker
from graph_builder import GRAPH_FILE, open_graph
from graph_store import GraphStore
from measure import OLD_SUMMARY_LENGTH, median_seconds
from networkx_store import NetworkXStore, export
from retriever import Retriever

# Dollars per million input tokens: normal, read from the cache, written to the cache.
# https://developers.openai.com/api/docs/pricing (2026-12-14)
PRICES = {OPENAI_MODEL: (2.00, 0.10, 2.50), OPENAI_DECISION_MODEL: (0.10, 0.01, 0.125)}


def table(header, *rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def duration(seconds):
    return f"{seconds:.1f} s" if seconds >= 1 else f"{seconds * 1000:.0f} ms"


# ------------------------------------------------------------------ check 1

def check_1(store):
    """The same retriever on LadybugDB and on a NetworkX copy of the graph."""
    copy_file = Path(tempfile.gettempdir()) / "graphrag_benchmark" / "app_graph.json"
    copy_file.parent.mkdir(exist_ok=True)
    export(store, copy_file)
    copy = NetworkXStore(copy_file)
    embed = Embedder(SAVED / "question_vectors.json")
    found = []
    for graph in (store, copy):
        retriever = Retriever(graph, embed)
        retriever.linker = EntityLinker(graph, embed, cache_file=SAVED / "question_decisions.json")
        contexts = [retriever.search(question["question"]) for question in load_questions()]
        found.append([([page["url"] for page in c.pages], c.entities, c.facts) for c in contexts])
    same = sum(a == b for a, b in zip(*found))
    large = load("all_pages")
    size = f"{large['pages']:,}"
    return f"""## Check 1: What changes with LadybugDB? (graph database)

NetworkX kept the graph in memory and built it again at every start. LadybugDB keeps it in one file. For a fair comparison, the same graph is put into both, and the app's retriever runs on both.

{table(
    ["", "NetworkX (before)", "LadybugDB (now)"],
    ["Start with the app's graph (209 pages, all facts)", duration(median_seconds(lambda: NetworkXStore(copy_file))), duration(median_seconds(lambda: GraphStore(GRAPH_FILE).close()))],
    [f"Start with the whole help center ({size} pages, no facts)", duration(large["start_networkx"]), duration(large["start_ladybugdb"])],
    [f"Find the 4 closest of {size} pages", duration(large["search_networkx"]), duration(large["search_ladybugdb"])],
)}

**Same results:** for {same} of {len(found[0])} questions, both return exactly the same pages, entities and graph facts. LadybugDB opens a file with 30 times as many pages in about the same time, because it only reads the parts a query needs.

The first row is measured again in every run, so it depends on the computer: a laptop on battery can need several times as long. The other two rows are saved measurements."""


# -------------------------------------------------------------- checks 2 and 3

def cited_pages(answer):
    """The help pages that an answer names as sources."""
    return set(re.findall(r"https://support\.wix\.com/[\w/%-]+", answer))


def check_2(store):
    """The labelled names in the app's graph, against exact names only."""
    exact = next(row for row in load("thresholds") if row["threshold"] is None)
    outcome, graph = compare_with_labels(store), graph_numbers(store)
    labels = read_json(LABELS_FILE, [])
    linkable = sum(bool(label["same"]) for label in labels)
    overview = load("overview")
    facts_from = [[row["question"], len(row["before"]["facts_from"]), len(row["now"]["facts_from"])] for row in overview]
    total = ["**Together**", *(f"**{sum(row[column] for row in facts_from)}**" for column in (1, 2))]
    question_only = sum(len(row["question_only"]["facts_from"]) for row in overview)
    cited = {kind: sum(len(cited_pages(row[kind]["answer"])) for row in overview) for kind in ("no_facts", "before", "now")}

    def examples(kind, limit):
        return "\n".join(f'| {row["name"]} | {row["entity"]} | {row["page"]} |' for row in outcome[kind][:limit])

    return f"""## Check 2: Do different names become one entity? (entity linking)

Before, two names were one entity only if they were written the same, and a question was linked to the entities that share words with it. Now a decision model scores each pair. A name on a page is linked from a score of {LINK_THRESHOLD} on, and a question from {QUESTION_THRESHOLD} on.

Checked with {len(labels)} names. What they mean was written down before any score was known ([how](README.md#the-labelled-names)). None of them is written like a name on an earlier page. For {linkable} of them, the same thing was already in the graph under another name.

{table(
    ["", "Exact names only (before)", "Entity linking (now)"],
    [f"Linked to the right entity (of {linkable})", exact["right"], len(outcome["right"])],
    [f"Linked to a wrong entity (of {len(labels)})", exact["wrong"], len(outcome["wrong"])],
    ["Entities in the graph", f'{exact["entities"]:,}', f'{graph["entities"]:,}'],
    ["Entities that connect two or more pages", exact["shared"], graph["shared"]],
)}

**What it does for questions.** The answer to "What can I do with the CMS?" is spread over many pages, but the page search brings only 4. Graph facts add what other pages say. One question for each thing that is named on ten or more pages (apart from "Wix" itself), and the number of other pages that the facts come from:

{table(["Question", "Names linked as before", "Entity linking (now)"], *facts_from, total)}

Linking helps most where a thing has several names, such as "CMS", "Wix CMS" and "Content Management System (CMS)". Most of the gain comes from linking the question: if the names on the pages stayed apart, the facts would come from {question_only} pages.

**What it does for answers.** The ten answers cite {cited["no_facts"]} help pages without graph facts, {cited["before"]} with names linked as before, and {cited["now"]} now. Both versions of each answer are in [answers.md](answers.md#overview-questions).

Right links (a selection):

| Name on the page | Linked to | Page |
|---|---|---|
{examples("right", 12)}

Wrong links (all):

| Name on the page | Linked to | Page |
|---|---|---|
{examples("wrong", 99)}

Missed (a selection): {", ".join(row["name"] for row in outcome["missed"][:8])}."""


def check_3():
    """Every graph that measure.py built with another threshold."""
    names = {0.0: "none: always link to the best candidate", LINK_THRESHOLD: f"**{LINK_THRESHOLD}** (the app)"}
    lines = [
        [
            names.get(row["threshold"], row["threshold"]),
            row["right"],
            row["wrong"],
            f'{row["right"] / (row["right"] + row["wrong"]):.0%}',
            f'{row["entities"]:,}',
        ]
        for row in load("thresholds")
        if row["threshold"] is not None
    ]
    best_scores = [max(scores) for scores in read_json(LINK_CACHE_FILE, {}).values()]
    unsure = sum(0.5 <= score < LINK_THRESHOLD for score in best_scores)
    return f"""## Check 3: What does the threshold change?

The graph is built again with other thresholds, and each graph is compared with the same labelled names.

{table(["Lowest score for a link", "Right links", "Wrong links", "Share of right links", "Entities in the graph"], *lines)}

Most scores are clear. In the whole graph, {len(best_scores):,} names were scored, and only {unsure} of them have their best score between 0.5 and {LINK_THRESHOLD}. A person could check that many."""


# ------------------------------------------------------------------ check 4

def check_4():
    """Tokens and input cost of each kind of call, with the cache and without."""
    parts = {
        "Reading the facts of 209 pages": (OPENAI_MODEL, load("extraction")["tokens"]),
        "Linking the names": (OPENAI_DECISION_MODEL, load("linking")["tokens"]),
        "Answering 50 questions": (OPENAI_MODEL, load("answers")["tokens"]),
    }
    rows = []
    for name, (model, tokens) in parts.items():
        normal, cached, written = PRICES[model]
        without = tokens["input"] * normal / 1e6
        rest = tokens["input"] - tokens["cached"] - tokens["written"]
        now = (rest * normal + tokens["cached"] * cached + tokens["written"] * written) / 1e6
        share = f'{tokens["cached"]:,} ({tokens["cached"] / tokens["input"]:.0%})'
        rows.append([name, f'{tokens["calls"]:,}', f'{tokens["input"]:,}', share, f"${without:.2f}", f"${now:.2f}"])
    caching = load("caching")
    calls = [
        [number, f'{old["cached"]:,} of {old["input"]:,}', f'{new["cached"]:,} of {new["input"]:,}']
        for number, (old, new) in enumerate(zip(caching["old"], caching["new"]), start=1)
    ]
    useless = sum(call["written"] > 0 for call in caching["old"])
    return f"""## Check 4: What does prompt caching save?

OpenAI reads the start of a prompt from its cache if an earlier prompt started with exactly the same text. Each prompt now has a fixed part (the rules) first, with a mark at its end, and the changing part last.

Tokens read from the cache for the first five pages, with the old prompt (rules and page in one message) and the new one:

{table(["Call", "Old prompt (before)", "New prompt (now)"], *calls)}

With the old prompt, OpenAI also wrote {useless} of the {len(calls)} whole prompts into its cache. Writing costs 25% extra, and no later call could use them, because every page is different.

Input tokens and input cost of a complete build and of 50 answers:

{table(["Step", "Model calls", "Input tokens", "From the cache", "Input cost without cache", "Input cost now"], *rows)}

The cache only makes input cheaper. The facts of the 209 pages also cost $1.48 for output, with and without the cache."""


# ------------------------------------------------------------------ check 5

def check_5():
    """The 200 questions: pages found, and sources in the answers."""
    questions = load("questions")
    by_id = {question["id"]: question for question in questions}

    def count(test):
        return sum(bool(test(set(q["answer_pages"]), q)) for q in questions)

    saved = load("answers")
    sample = saved["sample"]
    cited_before, cited = (
        sum(bool(cited_pages(row[answer]) & set(by_id[row["id"]]["answer_pages"])) for row in sample)
        for answer in ("answer_before", "answer")
    )
    missed = []
    for row in saved["missed_page"]:
        question = by_id[row["id"]]
        pages = set(question["answer_pages"]) - set(question["pages"])
        missed.append([bool(cited_pages(row[answer]) & pages) for answer in ("without_facts", "with_facts")])
    reached, reached_before = (
        sum(set(q["answer_pages"]) <= {*q["pages"], *q[facts]} for q in questions) - count(lambda need, q: need <= set(q["pages"]))
        for facts in ("facts_from", "facts_from_before")
    )
    by_words = [q for q in questions if q["old_found_by"] == "words"]
    words_right, words_now = (sum(q[pages][0] in q["answer_pages"] for q in by_words) for pages in ("old_pages", "pages"))
    large, links = load("all_pages"), load("links")
    return f"""## Check 5: Do customer questions get the right pages?

200 questions from Wix customers. The dataset names the page or pages that hold each answer. Before, the page search compared words and used the meaning only if no page shared enough words. Now it compares the meaning for every question.

The old search ran on the new pages too. It was made for short page summaries, so it got the start of each page, as long as a typical summary in the old data ({OLD_SUMMARY_LENGTH} characters).

{table(
    [f"Of {len(questions)} questions", "Before", "Now"],
    ["The first page found has the answer", count(lambda need, q: need & set(q["old_pages"][:1])), count(lambda need, q: need & set(q["pages"][:1]))],
    ["At least one page with the answer is among the 4 found", count(lambda need, q: need & set(q["old_pages"])), count(lambda need, q: need & set(q["pages"]))],
    ["All pages with the answer are among the 4 found", count(lambda need, q: need <= set(q["old_pages"])), count(lambda need, q: need <= set(q["pages"]))],
    ["Treated as a question about links, but is none", count(lambda need, q: q["old_link_question"]), count(lambda need, q: q["link_question"])],
)}

The difference comes from the {len(by_words)} questions for which shared words decided. Before, the first page was right for {words_right} of them, now for {words_now}. The others were matched by meaning before, too.

**Answers:** the model answered every fourth question twice: once with the pages and facts that the version before finds, and once with those the app finds now. Before, {cited_before} of {len(sample)} answers cited a page with the answer; now {cited} do. A model's answers vary a little from run to run, so a difference of one means nothing. All answers: [answers.md](answers.md).

**Questions with a missed page:** the page search misses a page for {len(missed)} questions. For {reached} of them, graph facts from the missed page reach the model (with names linked as before: {reached_before}). But the answers hardly change: the missed page is cited in {sum(b for _, b in missed)} of {len(missed)} answers with graph facts, and in {sum(a for a, _ in missed)} without. These customers ask for steps, the 4 pages found usually have them, and a graph fact is only one sentence.

**Questions about links** (fixed in an earlier version, checked again): for the ten pages with the most links, "Which pages does the help page ... link to?" brings {sum(row["arrived"] for row in links)} of their {sum(row["links"] for row in links)} links to the model.

**The whole help center:** with all {large["pages"]:,} pages instead of 209, a page with the answer is still among the 4 found for {large["right_page_found"]} of 200 questions, and first for {large["right_page_first"]}."""


# ------------------------------------------------------------------ check 6

def check_6():
    """What the MCP server returns, against what the app finds."""
    server, example = load("mcp_server"), load("claude_example")
    seconds = server["seconds"]
    linked, searched = set(example["linked_pages"]), set(example["pages"])
    return f"""## Check 6: Does Claude get what the app finds? (MCP server)

The server is new, so there is no "before". Instead, the {server["questions"]} questions were sent to it the way Claude does it, and the results were compared with what the app finds for the same questions.

{table(
    ["", "Result"],
    [f'Same 4 help pages as the app (of {server["questions"]} questions)', server["same_pages"]],
    [f'All graph facts that the app uses (of {server["questions"]} questions)', server["all_facts"]],
    [f'Failed calls (of {server["calls"]})', server["failed_calls"]],
    ["Time until Claude is connected", duration(seconds["connect"])],
    ["Time of a search_pages call", duration(seconds["search_pages"])],
    ["Time of a look_up_facts call", duration(seconds["look_up_facts"])],
    ["Time of an ask_question call, in which the app's model writes the answer", duration(seconds["ask_question"])],
)}

The times are medians: half of the calls were faster. The server loads the app's packages in the background, so the first call after a start takes about 7 seconds.

**An example from Claude Code.** Asked "{example["question"]}", Claude found the tools by itself, called {" and ".join(example["calls"])} at once and answered after {example["seconds"]} seconds. The answer links {len(linked)} help pages. The page search had found {len(linked & searched)} of them; the other {len(linked - searched)} are known only from graph facts. The whole example is in [saved/claude_example.json](saved/claude_example.json)."""


def quoted(answer):
    return "\n".join(f"> {line}" if line else ">" for line in answer.strip().splitlines())


def write_answers():
    """The answers behind checks 5 and 2, to read."""
    parts = [
        "# Answers\n\nA model wrote them, in one run. The second part starts at [Overview questions](#overview-questions).",
        "## 50 customer questions\n\nEvery fourth question of the dataset. The answer that the version before would get is shown if it does not cite a page with the answer.",
    ]
    questions = {question["id"]: question for question in load("questions")}
    for row in load("answers")["sample"]:
        question = questions[row["id"]]
        right = set(question["answer_pages"])
        pages = ", ".join(f"<{url}>" for url in question["answer_pages"])
        part = f"### {row['id']}: {question['question']}\n\nPages with the answer: {pages}. Cited: {'yes' if cited_pages(row['answer']) & right else 'no'}.\n\n{quoted(row['answer'])}"
        if not cited_pages(row["answer_before"]) & right:
            part += f"\n\nBefore:\n\n{quoted(row['answer_before'])}"
        parts.append(part)
    parts.append("## Overview questions\n\nThe ten questions of check 2, with names linked as before and as now.")
    for row in load("overview"):
        parts.append(f"### {row['question']}")
        for kind, title in (("before", "Before"), ("now", "Now")):
            pages = len(row[kind]["facts_from"])
            facts = f"{row[kind]['facts']} graph facts from {pages} other page{'s'[:pages != 1]}"
            parts.append(f"{title}, with {facts}:\n\n{quoted(row[kind]['answer'])}")
    (HERE / "answers.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")


def main():
    sys.stdout.reconfigure(errors="replace")
    store = open_graph()
    counts = store.counts()
    intro = f"""# Benchmark: results

Six checks. Checks 1, 2, 4 and 5 compare the way the app worked **before** with the way it works **now**, on the same data. Check 3 tries other thresholds, and check 6 compares the new MCP server with the app.

Data: {counts["Page"]} Wix help pages and 200 customer questions (WixQA). Graph: {counts["FACT"]:,} facts, {counts["Entity"]:,} entities, {counts["LINKS_TO"]:,} links. Models: {OPENAI_MODEL} (facts and answers), {OPENAI_DECISION_MODEL} (decisions), {OPENAI_EMBEDDING_MODEL} (embeddings). Run on {date.today().isoformat()}."""
    results = "\n\n".join([intro, check_1(store), check_2(store), check_3(), check_4(), check_5(), check_6()]) + "\n"
    (HERE / "RESULTS.md").write_text(results, encoding="utf-8", newline="\n")
    write_answers()
    store.close()
    print(results)


if __name__ == "__main__":
    main()
