"""The documentation the app answers questions about: the Wix help center.

WixQA (https://huggingface.co/datasets/Wix/WixQA, MIT license) is a public
dataset on Hugging Face with two parts the app uses:

  pages      a snapshot of 6,221 pages from the Wix help center
  questions  200 customer questions. Wix support experts wrote the
             answers and noted which pages hold them.

The app works with every page those 200 questions need: 209 pages. That gives
a corpus with a known answer page for each question and nothing hand-picked.
The dataset version is pinned, so every run sees exactly the same pages.
"""
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

DATASET = "Wix/WixQA"
DATASET_REVISION = "d662dc42479c14e202eccd832f8c4b66a035c4cc"
DATA_DIR = Path(__file__).resolve().parent / "data"
_PAGES_FILE = "wix_kb_corpus/wix_kb_corpus.jsonl"
_QUESTIONS_FILE = "wixqa_expertwritten/test.jsonl"
_HELP_CENTER = "support.wix.com"


# ------------------------------------------------------------- the dataset

def _read_dataset_file(name):
    """Read one file of the dataset; downloads it to data/ the first time."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=DATASET,
        filename=name,
        repo_type="dataset",
        revision=DATASET_REVISION,
        local_dir=DATA_DIR,
    )
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def load_questions():
    """The 200 expert-written questions: ``id``, ``question``, ``answer`` and ``pages``.

    ``pages`` are the URLs of the page(s) that hold the answer, as labelled in
    the dataset.
    """
    urls = {page["id"]: normalize_url(page["url"]) for page in _read_dataset_file(_PAGES_FILE)}
    return [
        {
            "id": f"Q{number}",
            "question": _one_line(record["question"]),
            "answer": record["answer"],
            "pages": [urls[page_id] for page_id in record["article_ids"]],
        }
        for number, record in enumerate(_read_dataset_file(_QUESTIONS_FILE), start=1)
    ]


def load_corpus_documents(all_pages=False):
    """The pages that answer the 200 questions, in the order the questions need them.

    Each page has a ``title``, ``url``, ``breadcrumbs`` (the product its title
    names), ``text``, ``sections`` and ``links``. ``all_pages`` returns the
    whole help center instead (the benchmark uses it to test a larger graph).
    """
    records = {record["id"]: record for record in _read_dataset_file(_PAGES_FILE)}
    titles = {normalize_url(record["url"]): _one_line(record["title"]) for record in records.values()}
    if all_pages:
        page_ids = list(records)
    else:
        page_ids = dict.fromkeys(
            page_id
            for question in _read_dataset_file(_QUESTIONS_FILE)
            for page_id in question["article_ids"]
        )
    return [_document(records[page_id], titles) for page_id in page_ids]


def _document(record, titles):
    parser = _PageParser()
    parser.feed(record["html_content"])
    parser.close()
    title = _one_line(record["title"])
    url = normalize_url(record["url"])
    links = []
    for text, target in parser.links:
        link = _normalize_link(target, url)
        if link:  # named by the title of its help page, or by the link text if it leads elsewhere
            links.append({"text": text, "name": titles.get(link["url"], text), **link})
    return {
        "title": title,
        "url": url,
        "breadcrumbs": _breadcrumbs(title),
        "text": f"# {title}\n{parser.text()}",
        "sections": parser.sections,
        "links": links,
    }


def _one_line(text):
    return " ".join(text.split())


def _breadcrumbs(title):
    """The product a title names: "Wix Stores Request: Restoring ..." gives ["Wix Stores"]."""
    product, separator, _ = title.partition(": ")
    product = product.removesuffix("Request").strip()
    return [product] if separator and product else []


# --------------------------------------------------------------------- URLs

def normalize_url(url, base_url=None):
    """One spelling per address, without the "#section" part.

    Help-center addresses also lose their query and final slash, because they
    lead to the same page without them.
    """
    absolute_url = urljoin(base_url, url.strip()) if base_url else url.strip()
    parsed = urlsplit(absolute_url)
    host = parsed.netloc.lower()
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        raise ValueError(f"Expected an absolute HTTP(S) URL, got: {url!r}")
    path, query = parsed.path, parsed.query
    if host == _HELP_CENTER:
        path, query = path.rstrip("/").lower(), ""
    return urldefrag(urlunsplit((parsed.scheme.lower(), host, path, query, "")))[0]


def _normalize_link(url, base_url):
    """``{"url", "fragment"}`` for a link, or None if it is not a web address."""
    try:
        target = normalize_url(url, base_url)
    except ValueError:
        return None
    return {"url": target, "fragment": urlsplit(url).fragment}


# ---------------------------------------------------------- HTML to plain text

class _PageParser(HTMLParser):
    """Turns a page's HTML into readable text, and collects its sections and links.

    Headings become "## ..." lines, list items "- ..." or "1. ..." lines. Text
    inside tabs (the same steps for the dashboard, the app, ...) gets the name
    of its tab as a heading, so the steps cannot be mixed up.
    """

    _NEW_LINE = {"div", "p", "br", "hr", "tr", "ul", "ol", "li", "h1", "h2", "h3", "h4", "table"}

    def __init__(self):
        super().__init__()
        self.sections = []  # {"id", "name"} of the headings that have their own address
        self.links = []  # (link text, address)
        self._lines = []
        self._words = []  # text of the line being built
        self._prefix = ""
        self._lists = []  # open lists: the next number, or None for bullets
        self._heading_id = None
        self._link = None  # (address, position in self._words) of the open link
        self._divs = []  # what each open <div> is, for the tabs
        self._tab_names = []

    def text(self):
        return "\n".join(self._lines)

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag in self._NEW_LINE:
            self._end_line()
        if tag == "div":
            css = attributes.get("class") or ""
            kind = next((k for k in ("headings-wrapper", "tab-heading", "tab-content") if k in css.split()), "")
            self._divs.append(kind)
            if kind == "headings-wrapper":
                self._tab_names = []
            elif kind == "tab-content" and self._tab_names:
                self._lines.append(f"### {self._tab_names.pop(0)}")
        elif tag in {"ul", "ol"}:
            self._lists.append(1 if tag == "ol" else None)
        elif tag == "li":
            indent = "  " * max(len(self._lists) - 1, 0)
            number = self._lists[-1] if self._lists else None
            self._prefix = f"{indent}{number}. " if number else f"{indent}- "
            if number:
                self._lists[-1] += 1
        elif tag in {"h1", "h2", "h3"}:
            self._prefix = "### " if attributes.get("level") == "4" else "## "
            self._heading_id = attributes.get("id") or None
        elif tag == "h4":
            self._prefix = "### "
        elif tag in {"td", "th"}:
            self._words.append(" | " if self._words else "")
        elif tag == "a" and attributes.get("href"):
            self._link = (attributes["href"], len(self._words))

    def handle_endtag(self, tag):
        if tag == "a" and self._link:
            address, start = self._link
            self._link = None
            self.links.append((self._clean(self._words[start:]), address))
        if tag in {"h1", "h2", "h3"} and self._heading_id:
            self.sections.append({"id": self._heading_id, "name": self._clean(self._words)})
            self._heading_id = None
        if tag == "div":
            kind = self._divs.pop() if self._divs else ""
            if kind == "tab-heading":
                self._tab_names.append(self._clean(self._words))
                self._words = []
        if tag in self._NEW_LINE:
            self._end_line()
        if tag in {"ul", "ol"} and self._lists:
            self._lists.pop()

    def handle_data(self, data):
        self._words.append(data)

    def close(self):
        super().close()
        self._end_line()

    def _end_line(self):
        line = self._clean(self._words)
        self._words = []
        if self._link:  # a link that continues on the next line
            self._link = (self._link[0], 0)
        if line:
            self._lines.append(self._prefix + line)
            self._prefix = ""

    @staticmethod
    def _clean(words):
        text = "".join(words).replace("\u200b", "").replace("\ufeff", "")  # invisible characters
        return " ".join(text.split())


if __name__ == "__main__":
    documents = load_corpus_documents()
    inside = {document["url"] for document in documents}
    links = [link for document in documents for link in document["links"]]
    print(f"{len(documents)} pages, {sum(len(d['text']) for d in documents):,} characters")
    print(f"{sum(len(d['sections']) for d in documents)} sections, {len(links)} links, "
          f"{sum(link['url'] in inside for link in links)} of them to pages of this corpus")
    print(f"{len(load_questions())} questions")
