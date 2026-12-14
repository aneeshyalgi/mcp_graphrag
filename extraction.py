"""Read facts from the pages with the chat model, and keep them in cache/triples.json.

Pages are only sent to the model if their facts are not saved yet, or if the
model, its settings, the extraction rules or the page text changed. The first
page goes alone, so that the fixed part of the prompt is in OpenAI's cache
(see prompt_cache.py) when the other pages follow, several at a time.
"""
from datetime import date

from langchain_core.callbacks import BaseCallbackHandler

from cache import CACHE_DIR, fingerprint, read_json, write_json
from config import OPENAI_MODEL, OPENAI_REASONING_EFFORT
from prompt_cache import TokenCount
from prompts import EXTRACTION_RULES
from rag import extraction_chain
from triple_rules import filter_valid_triples

TRIPLE_CACHE_FILE = CACHE_DIR / "triples.json"
PAGES_AT_ONCE = 12


class CountTokens(BaseCallbackHandler):
    """Adds the tokens of every chat model call to a TokenCount."""

    def __init__(self, tokens):
        self.tokens = tokens

    def on_llm_end(self, response, **kwargs):
        self.tokens.add_chat(response.generations[0][0].message.usage_metadata)


def extraction_key(document):
    """Fingerprint of everything that decides what the model extracts from a page."""
    return fingerprint(OPENAI_MODEL, OPENAI_REASONING_EFFORT, EXTRACTION_RULES, document["text"])


def extract_triples(documents, cache_file=TRIPLE_CACHE_FILE, refresh=False):
    """Extract evidence-backed triples from each document with the LLM.

    Returns ``(triples, tokens, complete)``. The model's output for each page
    is saved in ``cache_file`` and reused on the next start; ``refresh``
    ignores the saved output and ``cache_file=None`` switches saving off.
    Saved output is checked again with the current rules every time, so rule
    changes need no new extraction. A page whose extraction call fails is
    skipped and not saved, and ``complete`` is false.
    """
    saved = {} if refresh or cache_file is None else read_json(cache_file, {}).get("pages", {})
    keys = {document["url"]: extraction_key(document) for document in documents}
    output = {
        url: saved[url] for url, key in keys.items() if saved.get(url, {}).get("key") == key
    }
    missing = [document for document in documents if document["url"] not in output]
    tokens = TokenCount()

    if missing:
        print(f"\nExtracting facts from {len(missing)} of {len(documents)} pages...\n")
        try:
            for done, (document, result) in enumerate(_ask_model(missing, tokens), start=1):
                if isinstance(result, Exception):
                    print(f"[{done}/{len(missing)}] {document['title']}: failed ({result}); skipped")
                    continue
                output[document["url"]] = {
                    "key": keys[document["url"]],
                    "title": document["title"],
                    "extracted_on": date.today().isoformat(),
                    "output": result,
                }
                valid, rejected = filter_valid_triples(result, document["text"])
                dropped = f", {len(rejected)} dropped ({'; '.join(rejected)})" if rejected else ""
                print(f"[{done}/{len(missing)}] {document['title']}: {len(valid)} facts{dropped}")
        finally:  # keep what is done, even if the run is interrupted
            if cache_file is not None:
                ordered = {url: output[url] for url in keys if url in output}
                write_json(cache_file, {"model": OPENAI_MODEL, "pages": ordered})

    triples = []
    for document in documents:
        page = output.get(document["url"])
        if page:
            for triple in filter_valid_triples(page["output"], document["text"])[0]:
                triples.append({**triple, "source_url": document["url"], "source_title": document["title"]})

    reused = len(documents) - len(missing)
    print(f"\n{len(triples)} facts from {len(documents)} pages ({reused} pages reused from the saved output). {tokens}.")
    return triples, tokens, len(output) == len(documents)


def _ask_model(documents, tokens):
    """Yield ``(document, model output or exception)``, as the answers arrive."""
    settings = {"callbacks": [CountTokens(tokens)], "max_concurrency": PAGES_AT_ONCE}
    for batch in (documents[:1], documents[1:]):
        inputs = [{"text": document["text"]} for document in batch]
        for index, result in extraction_chain.batch_as_completed(inputs, settings, return_exceptions=True):
            yield batch[index], result
