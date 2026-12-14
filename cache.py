"""Small JSON files that keep model output between runs.

The app stores extracted triples and embeddings in the cache/ folder, so it
does not ask the model again for work it has already done. Each entry is
keyed by a fingerprint of everything that decides the model's output, so a
change to the model, the prompt or the page text is picked up automatically.
Delete the folder (or start the app with --refresh) to start over.
"""
import hashlib
import json
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / "cache"


def fingerprint(*parts):
    """A short hash of the given values, used as a cache key."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(str(part).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def read_json(path, default):
    """Read a cache file, or return ``default`` if it is missing or damaged."""
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, data, compact=False):
    """Write a cache file in one step, so an interrupted run cannot leave half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    text = json.dumps(data, indent=None if compact else 1, ensure_ascii=False)
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
