"""Turn texts into vectors with OpenAI embeddings, to compare them by meaning.

An embedding turns a text into a list of numbers (a vector), so that texts
with similar meaning get similar vectors. The graph stores one for every page
and every entity; a question gets one when it is asked. LadybugDB compares
them (graph_store.py), so this file only makes them and saves them, so that
no text has to be sent twice.
"""
import base64
from array import array

from langchain_openai import OpenAIEmbeddings

from cache import CACHE_DIR, fingerprint, read_json, write_json
from config import OPENAI_EMBEDDING_DIMENSIONS, OPENAI_EMBEDDING_MODEL

EMBEDDING_CACHE_FILE = CACHE_DIR / "embeddings.json"
_TEXTS_PER_CALL = 100


class Embedder:
    """Call it with a list of texts to get their vectors.

    With ``cache_file``, vectors are saved there and only new texts need a
    model call (``model_calls`` counts them).
    """

    def __init__(self, cache_file=None):
        self.cache_file = cache_file
        self.model_calls = 0
        self._client = OpenAIEmbeddings(
            model=OPENAI_EMBEDDING_MODEL, dimensions=OPENAI_EMBEDDING_DIMENSIONS, chunk_size=_TEXTS_PER_CALL
        )
        self._saved = read_json(cache_file, {}) if cache_file else {}

    def __call__(self, texts):
        keys = [fingerprint(OPENAI_EMBEDDING_MODEL, OPENAI_EMBEDDING_DIMENSIONS, text) for text in texts]
        missing = {key: text for key, text in zip(keys, texts) if key not in self._saved}
        if missing:
            vectors = self._client.embed_documents(list(missing.values()))
            self.model_calls += -(-len(missing) // _TEXTS_PER_CALL)
            self._saved.update({key: pack(vector) for key, vector in zip(missing, vectors)})
            if self.cache_file:
                write_json(self.cache_file, self._saved, compact=True)
        return [unpack(self._saved[key]) for key in keys]


def pack(vector):
    """A vector as short text, a quarter of the size of a JSON list of numbers."""
    return base64.b64encode(array("f", vector).tobytes()).decode("ascii")


def unpack(text):
    return array("f", base64.b64decode(text)).tolist()
