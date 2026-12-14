from langchain_core.output_parsers import JsonOutputParser

from config import llm
from prompts import extract_prompt, final_prompt
from retriever import format_facts, format_pages

extraction_chain = (
    extract_prompt
    | llm
    | JsonOutputParser()
)

rag_chain = (
    final_prompt
    | llm
)


def answer_question(question, context):
    """The model's answer, written from the retriever's ``Context`` for the question."""
    return rag_chain.invoke(
        {
            "document_context": format_pages(context.pages),
            "graph_context": format_facts(context.facts) or "No graph facts from other pages found.",
            "question": question,
        }
    )
