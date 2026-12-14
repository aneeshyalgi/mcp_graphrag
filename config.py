import os

from dotenv import load_dotenv, find_dotenv
from langchain_openai import ChatOpenAI

from prompt_cache import CACHE_OPTIONS

load_dotenv(find_dotenv(), override=True)

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6.1-sol")
# gpt-6.1-sol accepts reasoning_effort "low", "medium", "high" or "xhigh" and
# only the default temperature. gpt-5.1 also accepts "none", and only with
# "none" does it accept temperature=0.
OPENAI_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "low")

# Embeddings find pages and entities by meaning. text-embedding-3 models can
# return shorter vectors; 1024 numbers instead of 3072 keep the graph small.
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
OPENAI_EMBEDDING_DIMENSIONS = int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1024"))

# The Decisions API picks the entity a name refers to (entity_linking.py).
# gpt-6-luna is the only model it runs on so far.
OPENAI_DECISION_MODEL = os.getenv("OPENAI_DECISION_MODEL", "gpt-6-luna")
# A name on a page is linked to a known entity from this score on (0 to 1), and a
# customer's question to the entities it asks about. benchmark/ shows how the
# first was chosen. Higher: fewer wrong links, but more entities stay apart.
LINK_THRESHOLD = float(os.getenv("LINK_THRESHOLD", "0.85"))
QUESTION_THRESHOLD = float(os.getenv("QUESTION_THRESHOLD", "0.5"))

# ChatOpenAI reads OPENAI_API_KEY from the environment.
llm = ChatOpenAI(
    model=OPENAI_MODEL,
    reasoning_effort=OPENAI_REASONING_EFFORT,
    temperature=0 if OPENAI_REASONING_EFFORT == "none" else None,
    prompt_cache_options=CACHE_OPTIONS,
)

if __name__ == "__main__":
    print("ChatOpenAI LLM initialized with model:", OPENAI_MODEL)
    ## run a test query against the llm
    response = llm.invoke("Hello, how are you?")
    print("Test query response:", response.content)
