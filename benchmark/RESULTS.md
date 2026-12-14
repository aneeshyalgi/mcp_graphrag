# Benchmark: results

Six checks. Checks 1, 2, 4 and 5 compare the way the app worked **before** with the way it works **now**, on the same data. Check 3 tries other thresholds, and check 6 compares the new MCP server with the app.

Data: 209 Wix help pages and 200 customer questions (WixQA). Graph: 2,006 facts, 2,246 entities, 1,619 links. Models: gpt-6.1-sol (facts and answers), gpt-6-luna (decisions), text-embedding-3-large (embeddings). Run on 2026-12-14.

## Check 1: What changes with LadybugDB? (graph database)

NetworkX kept the graph in memory and built it again at every start. LadybugDB keeps it in one file. For a fair comparison, the same graph is put into both, and the app's retriever runs on both.

|  | NetworkX (before) | LadybugDB (now) |
| --- | --- | --- |
| Start with the app's graph (209 pages, all facts) | 206 ms | 24 ms |
| Start with the whole help center (6,221 pages, no facts) | 930 ms | 29 ms |
| Find the 4 closest of 6,221 pages | 415 ms | 21 ms |

**Same results:** for 200 of 200 questions, both return exactly the same pages, entities and graph facts. LadybugDB opens a file with 30 times as many pages in about the same time, because it only reads the parts a query needs.

The first row is measured again in every run, so it depends on the computer: a laptop on battery can need several times as long. The other two rows are saved measurements.

## Check 2: Do different names become one entity? (entity linking)

Before, two names were one entity only if they were written the same, and a question was linked to the entities that share words with it. Now a decision model scores each pair. A name on a page is linked from a score of 0.85 on, and a question from 0.5 on.

Checked with 402 names. What they mean was written down before any score was known ([how](README.md#the-labelled-names)). None of them is written like a name on an earlier page. For 96 of them, the same thing was already in the graph under another name.

|  | Exact names only (before) | Entity linking (now) |
| --- | --- | --- |
| Linked to the right entity (of 96) | 0 | 71 |
| Linked to a wrong entity (of 402) | 0 | 5 |
| Entities in the graph | 2,483 | 2,246 |
| Entities that connect two or more pages | 241 | 372 |

**What it does for questions.** The answer to "What can I do with the CMS?" is spread over many pages, but the page search brings only 4. Graph facts add what other pages say. One question for each thing that is named on ten or more pages (apart from "Wix" itself), and the number of other pages that the facts come from:

| Question | Names linked as before | Entity linking (now) |
| --- | --- | --- |
| What can I do in my site's dashboard? | 24 | 22 |
| What can I do in the Wix Editor? | 11 | 11 |
| What can I do with Wix Stores? | 12 | 12 |
| What can I do with Wix Payments? | 9 | 12 |
| What can I do in the Wix app? | 12 | 12 |
| What can I do with Wix Bookings? | 10 | 19 |
| What can I do with a Premium plan? | 6 | 8 |
| What can I do with the CMS? | 2 | 7 |
| What can I do in the Accept Payments tab? | 1 | 10 |
| What should I know about accepting payments? | 8 | 17 |
| **Together** | **95** | **130** |

Linking helps most where a thing has several names, such as "CMS", "Wix CMS" and "Content Management System (CMS)". Most of the gain comes from linking the question: if the names on the pages stayed apart, the facts would come from 119 pages.

**What it does for answers.** The ten answers cite 24 help pages without graph facts, 46 with names linked as before, and 49 now. Both versions of each answer are in [answers.md](answers.md#overview-questions).

Right links (a selection):

| Name on the page | Linked to | Page |
|---|---|---|
| Wix CMS | CMS | Getting Started with Wix |
| syncing sandbox deletions to live | syncing item deletions | CMS: Accessing and Syncing Your Sandbox and Live Collections |
| reassigning plan | reassigning Premium plan | Wix Editor: Publishing Your Site |
| collection view order synchronization | mirroring item order | CMS: About Filtering and Sorting Live Site Content with Datasets |
| mirrored collection item order | mirrored collection view order | CMS: Hiding, Sorting, and Filtering Fields in Your Collection View |
| external URL links | external links | Wix Editor: Adding a New Item to Your Site Menu |
| designing mobile site appearance | customizing mobile view | Wix Editor: Getting Started with the Wix Editor |
| selecting elements | element selection | Wix Editor: Using the Layers Panel |
| scheduled collection item visibility | scheduling item visibility | CMS: About Filtering and Sorting Live Site Content with Datasets |
| Editor | Wix Editor | Switching Your Site Template |
| collecting payments | accepting payments | Wix Mobile POS: Setting Up a Point of Sale with SumUp |
| connecting own domain | connecting a domain | Domain Structure after Purchasing a Site Plan |

Wrong links (all):

| Name on the page | Linked to | Page |
|---|---|---|
| swiping credit cards | swiping, tapping or inserting cards | Wix Mobile POS: Setting Up a Point of Sale with Square |
| setting up SumUp | connecting payment provider | Wix Mobile POS: Setting Up a Point of Sale with SumUp |
| transparent container box | container boxes | Wix Editor: Editing and Customizing Images |
| automatically configured DNS records | domain's DNS records | Wix Domain Assistant |
| selected yearly Premium plans | selected yearly site plans | Purchasing a Domain from Wix |

Missed (a selection): restoring deleted elements, Wix dashboard, HTML component, element alignment, Site Pages panel, preventing site indexing, collection selection, HTML app.

## Check 3: What does the threshold change?

The graph is built again with other thresholds, and each graph is compared with the same labelled names.

| Lowest score for a link | Right links | Wrong links | Share of right links | Entities in the graph |
| --- | --- | --- | --- | --- |
| none: always link to the best candidate | 37 | 364 | 9% | 52 |
| 0.5 | 79 | 15 | 84% | 2,184 |
| 0.7 | 75 | 9 | 89% | 2,218 |
| **0.85** (the app) | 71 | 5 | 93% | 2,246 |
| 0.95 | 45 | 0 | 100% | 2,356 |

Most scores are clear. In the whole graph, 2,502 names were scored, and only 84 of them have their best score between 0.5 and 0.85. A person could check that many.

## Check 4: What does prompt caching save?

OpenAI reads the start of a prompt from its cache if an earlier prompt started with exactly the same text. Each prompt now has a fixed part (the rules) first, with a mark at its end, and the changing part last.

Tokens read from the cache for the first five pages, with the old prompt (rules and page in one message) and the new one:

| Call | Old prompt (before) | New prompt (now) |
| --- | --- | --- |
| 1 | 0 of 3,054 | 0 of 3,058 |
| 2 | 0 of 2,147 | 1,304 of 2,151 |
| 3 | 0 of 1,427 | 1,304 of 1,431 |
| 4 | 0 of 2,206 | 1,304 of 2,210 |
| 5 | 0 of 2,577 | 1,304 of 2,581 |

With the old prompt, OpenAI also wrote 4 of the 5 whole prompts into its cache. Writing costs 25% extra, and no later call could use them, because every page is different.

Input tokens and input cost of a complete build and of 50 answers:

| Step | Model calls | Input tokens | From the cache | Input cost without cache | Input cost now |
| --- | --- | --- | --- | --- | --- |
| Reading the facts of 209 pages | 209 | 467,530 | 272,536 (58%) | $0.94 | $0.42 |
| Linking the names | 2,502 | 6,262,897 | 2,942,352 (47%) | $0.63 | $0.36 |
| Answering 50 questions | 50 | 289,013 | 55,000 (19%) | $0.58 | $0.47 |

The cache only makes input cheaper. The facts of the 209 pages also cost $1.48 for output, with and without the cache.

## Check 5: Do customer questions get the right pages?

200 questions from Wix customers. The dataset names the page or pages that hold each answer. Before, the page search compared words and used the meaning only if no page shared enough words. Now it compares the meaning for every question.

The old search ran on the new pages too. It was made for short page summaries, so it got the start of each page, as long as a typical summary in the old data (433 characters).

| Of 200 questions | Before | Now |
| --- | --- | --- |
| The first page found has the answer | 146 | 166 |
| At least one page with the answer is among the 4 found | 179 | 196 |
| All pages with the answer are among the 4 found | 159 | 185 |
| Treated as a question about links, but is none | 12 | 0 |

The difference comes from the 65 questions for which shared words decided. Before, the first page was right for 40 of them, now for 60. The others were matched by meaning before, too.

**Answers:** the model answered every fourth question twice: once with the pages and facts that the version before finds, and once with those the app finds now. Before, 46 of 50 answers cited a page with the answer; now 49 do. A model's answers vary a little from run to run, so a difference of one means nothing. All answers: [answers.md](answers.md).

**Questions with a missed page:** the page search misses a page for 15 questions. For 10 of them, graph facts from the missed page reach the model (with names linked as before: 2). But the answers hardly change: the missed page is cited in 1 of 15 answers with graph facts, and in 0 without. These customers ask for steps, the 4 pages found usually have them, and a graph fact is only one sentence.

**Questions about links** (fixed in an earlier version, checked again): for the ten pages with the most links, "Which pages does the help page ... link to?" brings 294 of their 294 links to the model.

**The whole help center:** with all 6,221 pages instead of 209, a page with the answer is still among the 4 found for 155 of 200 questions, and first for 94.

## Check 6: Does Claude get what the app finds? (MCP server)

The server is new, so there is no "before". Instead, the 200 questions were sent to it the way Claude does it, and the results were compared with what the app finds for the same questions.

|  | Result |
| --- | --- |
| Same 4 help pages as the app (of 200 questions) | 200 |
| All graph facts that the app uses (of 200 questions) | 200 |
| Failed calls (of 405) | 0 |
| Time until Claude is connected | 2.0 s |
| Time of a search_pages call | 300 ms |
| Time of a look_up_facts call | 870 ms |
| Time of an ask_question call, in which the app's model writes the answer | 6.2 s |

The times are medians: half of the calls were faster. The server loads the app's packages in the background, so the first call after a start takes about 7 seconds.

**An example from Claude Code.** Asked "What can I do with the CMS in Wix?", Claude found the tools by itself, called search_pages and look_up_facts at once and answered after 15 seconds. The answer links 9 help pages. The page search had found 1 of them; the other 8 are known only from graph facts. The whole example is in [saved/claude_example.json](saved/claude_example.json).
