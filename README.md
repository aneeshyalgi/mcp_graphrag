# GraphRAG Pipeline using LangChain, OpenAI, and LadybugDB

## Overview

This project answers questions about a help center with GraphRAG (Graph Retrieval-Augmented Generation): a search finds the pages closest to the question, a knowledge graph adds facts from other pages, and a chat model writes the answer with its sources. It uses:

* LangChain
* OpenAI: a chat model, an embedding model and the Decisions API
* LadybugDB, a graph database that runs inside the app and keeps the whole graph in one file
* [WixQA](https://huggingface.co/datasets/Wix/WixQA), a public dataset on Hugging Face with help pages and 200 customer questions, published by Wix under the MIT license

The graph is built once. Later starts only open the file, without any model call. Questions can be asked on the command line or through Claude, which gets the graph as a tool.

### What is new in this version

| | Before | Now |
|---|---|---|
| Graph | NetworkX, in memory, built at every start | LadybugDB, one file, built once and queried with Cypher |
| Data | 22 EY Fabric page summaries (two JSON files) | 209 Wix help pages with their full text, and 200 customer questions with labelled answer pages |
| Same thing, different names | Two entities, unless the names were written the same. A question was matched to entities by shared words | Entity linking: a decision model scores "is this the same thing?", and a threshold decides, for names on pages and for questions |
| Prompts | Every call paid the full price for the instructions | Prompt caching: the fixed part of each prompt is read from OpenAI's cache |
| Page search | By words, by meaning only if no word fits | By meaning for every question |
| Who can ask the graph | Only someone who runs the app | Claude too, through an MCP server with three tools |

The version before is kept in `previous_version/`. Only its page search is published ([previous_version/retriever.py](./previous_version/retriever.py)), because the benchmark compares with it.

---

## How It Works

### 1. The data

[data.py](./data.py) downloads WixQA from Hugging Face the first time (pinned to one version, saved in `data/`). The app uses every page that the 200 expert-written questions need: 209 pages. So each question has a known answer page, and nothing is picked by hand. The loader turns the HTML into plain text and collects each page's headings and links.

### 2. Knowledge extraction

The chat model reads each page and returns facts, each with a short exact quote from the page:

```text
(Head: Type) --[RELATION]--> (Tail: Type), "quote"
```

The prompt ([prompts.py](./prompts.py)) defines 7 entity types and 11 relations. [triple_rules.py](./triple_rules.py) drops every fact that breaks a rule: the quote must be on the page, a fact is about what the page explains and not about the page itself, and its relation must fit the types. The model's output is saved in `cache/triples.json`; a page is only read again if the model, the rules or the page text changed.

### 3. Entity linking

Help pages use different names for the same thing, such as "CMS", "Wix CMS" and "Content Management System (CMS)". [entity_linking.py](./entity_linking.py) connects them in two steps:

1. **Search.** For each name, the database finds the known entities that could be meant: the 4 closest in meaning and the 4 that share the rarest words.
2. **Decision.** OpenAI's Decisions API gets one yes/no question per candidate, such as *The name "CMS" on this page and the known entity "Wix CMS" are the same thing.* It writes no text; it answers with a probability from 0 to 1. This is the score.

The name is linked to the candidate with the best score if the score is at least `LINK_THRESHOLD` (0.85). Otherwise it becomes a new entity. The threshold is strict on purpose: a wrong link mixes the facts of two things, a missed link only leaves a second entity. Two more rules: names that are written the same are linked without asking, and on one page an entity gets only one name.

The Decisions API is OpenAI's version of what TypeSafe's Jev does: a small model made for decisions instead of text. It was chosen over Jev because the project already uses an OpenAI key.

### 4. The knowledge graph

[graph_store.py](./graph_store.py) holds all database code. The graph in `cache/graph.lbdb`:

```text
(Page)   ──LINKS_TO──►     (Page) or (Resource)    a link on the page; a Resource is outside the 209 pages
(Page)   ──IN_SECTION──►   (Section)               the product the page title names
(Page)   ──HAS_SECTION──►  (Section)               a heading with its own address
(Page)   ──MENTIONS──►     (Entity)                a name on the page, with its link score
(Entity) ──FACT──►         (Entity)                a fact, with relation, quote and source page
```

Pages and entities also store their embedding, so the database finds the closest ones itself. [graph_builder.py](./graph_builder.py) builds the graph and notes what it was built from. If the dataset, the facts, a model, the rules, the threshold or the build code changes, the next start builds it again.

### 5. Retrieval

[retriever.py](./retriever.py) collects the context for one question:

* **Pages:** the 4 pages closest in meaning, with their full text.
* **Entities:** the question is linked to the entities it asks about, in the same way as names on a page.
* **Graph facts:** a walk of up to 3 facts from these entities. Only facts from *other* pages are used, because the text of the 4 pages is already there: at most 25 facts, and at most 5 per page. Facts about the entities themselves come first, then facts further away; among equally near facts, the page closest to the question comes first. The walk does not go through entities named on more than 10 pages, such as "Wix Editor", because they connect nearly everything. If the question is about such an entity, its own facts are used.

If the customer asks for links ("Which pages link to ...?"), all links of the best page come first. One more yes/no question in the same request detects this.

### 6. Prompt caching

OpenAI stores the start of a prompt and reads it at a lower price when the next prompt starts with exactly the same text: $0.10 instead of $2.00 per million tokens for `gpt-6.1-sol`. [prompt_cache.py](./prompt_cache.py) makes every model call use this. Each prompt has a fixed part (the rules, more than 1,024 tokens, the minimum for the cache) that comes first and is marked, and a variable part (the page, the name or the question) that comes last. The app prints how many tokens came from the cache. Embeddings have no prompt cache; their vectors are saved in `cache/embeddings.json` instead.

### 7. MCP server

MCP (Model Context Protocol) is an open standard that lets AI assistants use outside tools. [mcp_server.py](./mcp_server.py) offers the graph to Claude in this way, as three tools that only read:

| Tool | What it returns |
|---|---|
| `search_pages` | The 4 help pages closest to the question, with their full text |
| `look_up_facts` | The things the question is about, with their scores, and the graph facts about them, each with its quote and its page |
| `ask_question` | The app's own answer, with its sources |

For a question about Wix, Claude calls the first two at once and writes the answer itself. The tools run the same code as the app ([mcp_tools.py](./mcp_tools.py)), so Claude gets what the app finds. Each call opens the saved graph and closes it again: the app can run, or build a new graph, while Claude is connected. Claude starts and stops the server itself.

---

### Limitations

* Graph facts help most with overview questions, such as "What can I do in the Accept Payments tab?". For a question about one task, the 4 pages usually have everything already.
* Entity linking is careful, so some different names for the same thing stay apart. [The benchmark](./benchmark/RESULTS.md) shows how many.
* Names that are written the same are always linked. A few general names mix two meanings, such as "advanced settings" in the CMS and in the Studio Editor.
* A graph fact is one sentence from a page, not the whole page. If the answer needs the full steps of a page that the search missed, the answer stays incomplete.
* The walk looks at facts near the question's entities; a page without useful facts can only be found by the page search.
* The MCP server runs on the same computer as Claude. Assistants that only accept a web address, such as Copilot Studio, cannot use it yet.

---

## Project Structure

| File | Purpose |
|---|---|
| [app.py](./app.py) | Main application: asks for questions and prints the context and the answer |
| [config.py](./config.py) | Models and thresholds |
| [data.py](./data.py) | Downloads the dataset and reads pages and questions |
| [prompts.py](./prompts.py) | The prompts: extraction, entity linking, answers |
| [prompt_cache.py](./prompt_cache.py) | Splits prompts for the prompt cache and counts tokens |
| [extraction.py](./extraction.py) | Reads facts from the pages with the chat model |
| [triple_rules.py](./triple_rules.py) | The rules a fact must follow |
| [embeddings.py](./embeddings.py) | Turns texts into vectors |
| [entity_linking.py](./entity_linking.py) | Links names and questions to entities |
| [graph_store.py](./graph_store.py) | The LadybugDB database: schema and all queries |
| [graph_builder.py](./graph_builder.py) | Builds the graph once, or opens it |
| [retriever.py](./retriever.py) | Finds the pages and graph facts for a question |
| [rag.py](./rag.py) | The LangChain chains |
| [mcp_server.py](./mcp_server.py) | The MCP server: describes the three tools for Claude |
| [mcp_tools.py](./mcp_tools.py) | What the three tools do |
| [cache.py](./cache.py) | Small JSON files for saved model output |
| [render_graph_diagram.py](./render_graph_diagram.py) | Draws the graph schema ([graph_structure.png](./graph_structure.png)) |
| [benchmark/](./benchmark/README.md) | Six checks of this version, with results |
| `cache/` | The graph, facts, vectors and decisions; delete it to start over |
| `data/` | The downloaded dataset |
| [previous_version/](./previous_version/) | The NetworkX version on EY Fabric data. Only its page search is published |

---

## Installation

Windows (PowerShell), with Python 3.11:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Linux/Mac:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`ladybug` is pinned to 0.18.3. Newer versions (0.19 and later) need OpenSSL files on Windows that the package does not contain.

## Configuration

Create a `.env` file in the project folder:

```dotenv
OPENAI_API_KEY=<your-api-key>
# Optional, these are the defaults:
OPENAI_MODEL=gpt-6.1-sol
OPENAI_REASONING_EFFORT=low
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
OPENAI_EMBEDDING_DIMENSIONS=1024
OPENAI_DECISION_MODEL=gpt-6-luna
LINK_THRESHOLD=0.85
QUESTION_THRESHOLD=0.5
```

`LINK_THRESHOLD` is the lowest score that links a name on a page to a known entity; `QUESTION_THRESHOLD` is the same for a customer's question. A changed link threshold builds the graph again at the next start (one to two minutes).

---

## Running the Project

```powershell
.venv\Scripts\python app.py
.venv\Scripts\python app.py --refresh   # read the facts of every page with the model again
```

The first start downloads the dataset and builds the graph, which takes one to two minutes. It needs no model call for this, because the facts, the vectors and the link decisions are already saved in `cache/`. Later starts only open the graph. Without the saved files, the first start also reads all pages with the model: about six minutes and $2.30 in total. Each question needs one embedding call, one decision call and one chat call.

### Use it from Claude

Run the app once first, so that the graph exists. Then connect Claude, with the full paths of your project folder.

**Claude Code** (once, from the project folder):

```powershell
claude mcp add graphrag -- "C:\path\to\project\.venv\Scripts\python.exe" "C:\path\to\project\mcp_server.py"
```

This connects it for this project only; with `--scope user` it works in every folder. New sessions have the tools right away, and `/mcp` shows whether the server is connected.

**Claude desktop app:** open Settings > Developer > Edit Config, add this, and restart the app:

```json
{
  "mcpServers": {
    "graphrag": {
      "command": "C:\\path\\to\\project\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\project\\mcp_server.py"]
    }
  }
}
```

Then just ask, for example *What can I do with the CMS in Wix?* Claude finds the tools by itself and asks for permission the first time. A call sends the question to OpenAI and needs the same `.env` file as the app. After a change to `.env` or to the code, reconnect the server (in Claude Code with `/mcp`).

---

## Graph Structure Diagram

```powershell
.venv\Scripts\python render_graph_diagram.py
```

This needs [Graphviz](https://graphviz.org/download/) (`dot` on your PATH). The diagram shows the schema, not every node.

---

## Future Improvements

* **The MCP server for a team:** today it runs on one computer. With a web address and a sign-in, colleagues could use it too, and so could assistants that do not start local programs.
* **The whole help center:** read all 6,221 pages (an estimated $50). The database is fast enough for that. But among so many pages, the page search finds a page with the answer for 155 of the 200 questions instead of 196 ([benchmark](./benchmark/RESULTS.md)), so it would need a second step that checks more than 4 pages. The decision model could score those too.
* **A review list for close scores:** show a person the names that scored just below the threshold.

---

## License

This project is open-source and available under the MIT License. The WixQA dataset is published by Wix under the MIT License.
