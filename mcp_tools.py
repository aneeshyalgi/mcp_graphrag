"""What the tools of mcp_server.py do: a question in, text for the assistant out.

Every call opens the saved graph and closes it again. So the app can run, or
build a new graph, while an assistant is connected.
"""
from contextlib import closing

from mcp.server.mcpserver.exceptions import ToolError

from embeddings import Embedder
from graph_builder import open_saved_graph
from rag import answer_question
from retriever import MAX_PAGES, Retriever, format_entities, format_facts, format_pages

embed = Embedder()


def search_pages(question):
    [vector] = embed([question])
    with closing(_graph()) as store:
        return format_pages(store.similar_pages(vector, MAX_PAGES))


def look_up_facts(question):
    with closing(_graph()) as store:
        context = Retriever(store, embed).search(question, all_facts=True)
    if not context.facts:
        return "The graph has no facts about what this question asks. The help pages may have the answer: use search_pages."
    about = f"The question is about: {format_entities(context.entities)}\n\n" if context.entities else ""
    return about + format_facts(context.facts)


def ask_question(question):
    """The same steps as in app.py."""
    with closing(_graph()) as store:
        context = Retriever(store, embed).search(question)
    return answer_question(question, context).text


def _graph():
    """The graph that the app saved. It is never built here, because that takes minutes."""
    store = open_saved_graph()
    if store is None:
        raise ToolError(
            "The saved graph is missing or out of date. Start the app once (python app.py), which builds it, "
            "and then reconnect this server (in Claude Code: /mcp)."
        )
    return store
