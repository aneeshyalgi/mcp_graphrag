"""Ask questions about the Wix help center on the command line."""
import argparse
import sys

from openai import OpenAIError

from embeddings import Embedder
from graph_builder import open_graph
from prompt_cache import TokenCount
from rag import answer_question
from retriever import Retriever, format_entities, format_facts


def print_context(context):
    print("\nHelp pages:\n")
    for page in context.pages:
        print(f"- {page['title']} - {page['url']}")
    if context.entities:
        print(f"\nThe question is about: {format_entities(context.entities)}")
    if context.facts:
        print(f"\nGraph facts:\n\n{format_facts(context.facts)}")


def main():
    parser = argparse.ArgumentParser(description="Ask questions about the Wix help center.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="read the facts of every page with the model again instead of reusing the saved ones in cache/",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # a symbol the console cannot show must not stop the app

    store = open_graph(refresh=args.refresh)
    counts = store.counts()
    print(
        f"\nKnowledge graph: {counts['Page']} pages, {counts['Entity']:,} entities, "
        f"{counts['FACT']:,} facts, {counts['LINKS_TO']:,} links."
    )
    retriever = Retriever(store, Embedder())

    print("\nAsk a question about Wix. Enter 'q' or 'exit' to quit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except EOFError:
            print("\nInput closed. Exiting.")
            break

        if not question:
            continue
        if question.casefold() in {"q", "quit", "exit"}:
            print("Goodbye.")
            break

        try:
            context = retriever.search(question)
            print_context(context)
            response = answer_question(question, context)
        except OpenAIError as error:
            print(f"\nThis question failed: {error}")
            continue

        tokens = TokenCount()
        tokens.add_chat(response.usage_metadata)
        print(f"\nAnswer:\n\n{response.content}\n\n({tokens})")


if __name__ == "__main__":
    main()
