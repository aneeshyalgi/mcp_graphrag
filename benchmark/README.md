# Benchmark

Six checks for the changes of this version. Each check asks one question and answers it with a plain count. Checks 1, 2, 4 and 5 compare **before** with **now** on the same data, check 3 tries other thresholds, and check 6 compares the new MCP server with the app.

| Check | Change | Question |
|---|---|---|
| 1 | LadybugDB | Does it return the same as NetworkX, and what does a start cost? |
| 2 | Entity linking | Do different names for the same thing become one entity? |
| 3 | Threshold | What does the lowest score for a link change? |
| 4 | Prompt caching | How many tokens come from the cache, and what does that save? |
| 5 | New data and page search | Do the right pages reach the model, and does the answer cite them? |
| 6 | MCP server | Does Claude get what the app finds, and how fast? |

Results: [RESULTS.md](RESULTS.md). The answers to 50 customer questions and to ten overview questions: [answers.md](answers.md).

The benchmark of the version before, with the EY Fabric data, is in `previous_version/benchmark/`, which is not published.

## How to run

From the project folder:

```powershell
.venv\Scripts\python benchmark\run_benchmark.py      # the checks, from the saved measurements (about a minute, no model call)
.venv\Scripts\python benchmark\measure.py            # measures everything again (about 35 minutes, about $4.60)
.venv\Scripts\python benchmark\measure.py answers    # measures one part again
```

Models do not give exactly the same output on every run. That is why the measurements are saved: the checks always count the same data, so their results can be repeated and checked.

## Files

| File | What it is |
|---|---|
| `measure.py` | Step 1: everything that asks a model or takes minutes. Saves each part in `saved/` |
| `run_benchmark.py` | Step 2: the six checks. Writes `RESULTS.md` and `answers.md` |
| `networkx_store.py` | The same graph in NetworkX, as the app kept it before. Check 1 compares it with LadybugDB |
| `common.py` | Paths, and the comparison of a graph with the labelled names |
| `linking_labels.json` | 402 names with the right answer: which known names mean the same thing |
| `saved/` | The measurements. `claude_example.json` is one question asked in Claude Code, recorded once |

## The labelled names

Checks 2 and 3 need to know which names really mean the same thing. No dataset has that for these pages, so 402 names were labelled for this benchmark:

* **Which names:** only names that no earlier page writes the same way. 225 were drawn at random. 177 more were drawn from the names that look similar to a known one, because random names are mostly new.
* **How:** Claude, the AI assistant that wrote this version, read the name, its quote and its page title next to the most similar known names, and noted which ones mean the same thing. This was done before any score of the decision model was known. Names that the help pages do not settle were left out.
* **What to keep in mind:** no person has checked the labels. The wording of the linking rules and the threshold of 0.85 were chosen with the same 402 names, so expect slightly more mistakes on new pages.

In `linking_labels.json`, `same` lists the known names that mean the same thing (empty: the name is new), and `different` the similar names that were compared and do not.
