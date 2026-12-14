"""
Lesson 10.6: Retrieval workbench - chunks, lexical and vector search, fusion, reranking

WHAT YOU WILL LEARN
-------------------
* How to score a retriever on its own, before any answer is written: a set of
  labelled questions, and for each one the passage that must reach the model.
* What chunk size and overlap do to that score, and what they cost in tokens.
* How lexical search works (BM25, written out) and where it beats and loses to
  vector search. The vectors here are a labelled TOY, not a real embedding model.
* How reciprocal rank fusion joins two rankings, why its gain shows in a wide
  candidate set, and how a model reranks that set down to the few passages sent.
* What one line of context in front of each chunk repairs (contextual retrieval).
* When a loop with search and read tools beats one-shot retrieval, what it costs
  in calls and tokens, and when to skip retrieval and cache the whole corpus.

WHY IT MATTERS
--------------
A grounded answer is only as good as the passages the model was given. When a
retrieval-backed assistant is wrong, the cause is usually found before the model
wrote a word: the fact was cut in two by a chunk boundary, the question used
other words than the document, or the right passage sat at rank 8 and only 3
were sent. Each of those has its own fix and none of them is a better prompt.
This lesson builds a retriever in small pieces on one corpus and scores every
piece, so you can see which fix moves which kind of question.

HOW TO RUN
----------
    python run.py 10.6                    reranker and search loop on your local model
    python run.py 10.6 --offline          scripted replies, the same output every run
    python run.py 10.6 --provider claude  the same model calls go to Claude (all small)

WORDS USED
----------
corpus       all the documents the assistant may be asked about.
chunk        a piece of a document: the unit that is indexed, retrieved and sent.
overlap      words repeated at the start of the next chunk, so a fact on a boundary survives.
evidence     the phrase that must be in the retrieved text for a question to be answerable.
recall@k     here: the share of questions whose evidence is ALL inside the top k chunks.
             Lesson 13.3 calls this "full recall@k" and keeps the name recall@k for
             the share of a question's relevant passages that were found.
lexical      matching on the words themselves. BM25 is the standard lexical ranking formula.
embedding    a list of numbers that stands for the meaning of a text; close lists, close meaning.
fusion       merging several rankings into one. RRF does it from rank positions alone.
reranking    a second, slower pass that reorders a wide candidate set and keeps the best few.
context line one line added to a chunk before indexing that says where it comes from.
two-hop      a question whose answer needs two passages, the second named by the first.
agentic search  a loop in which the model searches, reads and searches again (lesson 5.2).
"""

import json
import math
import re
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    Script, chat, claude_model, claude_request, current_provider, estimate_tokens, pricing,
    run_agent, run_lesson, show,
)
from lab.config import DEFAULT_CLAUDE_MODEL  # noqa: E402

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
# -------
# https://platform.claude.com/docs/en/build-with-claude/embeddings      (no Anthropic embedding model; input_type)
# https://www.anthropic.com/engineering/contextual-retrieval            (context lines, BM25 + embeddings, reranking)
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching  (cache_control, lifetimes, minimum length)
# https://platform.claude.com/docs/en/build-with-claude/batch-processing (batches and caching together)
# https://platform.claude.com/docs/en/build-with-claude/structured-outputs (output_config.format)
# https://platform.claude.com/docs/en/build-with-claude/effort          (default effort; thinking counts toward max_tokens)
# https://platform.claude.com/docs/en/build-with-claude/thinking        (thinking billed as output; "disabled" per model)
# https://platform.claude.com/docs/en/build-with-claude/search-results  (search_result blocks)
# https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents ("just in time" context)
# https://code.claude.com/docs/en/tools-reference                       (Read, Grep, Glob)
# https://code.claude.com/docs/en/large-codebases                       (an existing index as an MCP tool)
# https://code.claude.com/docs/en/agent-sdk/python                      (allowed_tools, cwd)
# BM25, cosine similarity and reciprocal rank fusion are general retrieval knowledge.
# Prices and model ids come from lab/pricing.py, never from this file.

DATA = Path(__file__).resolve().parent / "data"
SCRIPTED = json.loads((DATA / "06_scripted.json").read_text(encoding="utf-8"))
QUESTIONS = json.loads((DATA / "06_questions.json").read_text(encoding="utf-8"))["questions"]
GROUPS = json.loads((DATA / "06_word_groups.json").read_text(encoding="utf-8"))["groups"]
# The corpus: 21 short documents of the workshop (bike sheet, parts catalogue,
# service manuals, bulletins, policies). Original text written for this lab.
DOCS = {path.stem.removeprefix("06_doc_"): path.read_text(encoding="utf-8").strip()
        for path in sorted(DATA.glob("06_doc_*.md"))}
TITLES = {name: text.splitlines()[0].lstrip("# ").strip() for name, text in DOCS.items()}
KINDS = ["plain", "paraphrase", "identifier", "needs context", "two-hop"]

TOP_K = 3      # chunks sent to the model with the question
WIDE = 10      # candidates kept from each ranking before fusion and reranking
RRF_K = 60     # the constant of reciprocal rank fusion (60 is the usual default)
ANSWER_OUT = 60        # tokens assumed for a short answer, for the estimates only
RERANK_OUT = 80        # tokens assumed for the order a reranker writes (its thinking is NOT counted)
RERANK_MAX = 1000      # max_tokens of a rerank request: thinking counts toward it, so leave room
CONTEXT_OUT = 75       # tokens assumed for a model-written context line (the article says 50 to 100)
# Model ids are read from lab/pricing.py, not typed here: your configured model
# for the price arithmetic, and the cheapest tier in the table for the passes a
# small model would run (reranking, writing context lines).
PRICE_MODEL = claude_model() if claude_model() in pricing.MODELS else DEFAULT_CLAUDE_MODEL
SMALL_MODEL = min(pricing.MODELS.values(), key=lambda price: price.input).model
LOCAL = {"ollama": {"options": {"num_ctx": 8192}}}   # keep long prompts whole on a local model (lesson 3.1)

ANSWER_SYSTEM = ("You answer questions for the mechanics and the service desk of Spoke & Sprocket, a "
                 "bicycle workshop. Use only the passages you are given and name the ones you used.")
RERANK_SYSTEM = (
    "You order passages for a question asked at Spoke & Sprocket, a bicycle workshop. Put first the "
    "passages that are needed to answer it. A passage that names the part or bulletin the question "
    "depends on is needed too, next to the passage that holds the answer. Reply with JSON only: "
    '{"order": ["id", ...]} listing every passage id once, best first.')
RERANK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["order"],
                 "properties": {"order": {"type": "array", "items": {"type": "string"}}}}
AGENT_SYSTEM = (
    "You answer questions for the mechanics and the service desk of Spoke & Sprocket, a bicycle "
    "workshop. Use the tools; never answer from memory. A passage may point at a part number or a "
    "bulletin. Follow it before you answer, because a bulletin overrides the catalogue and the "
    "manuals. Answer in one or two sentences and name the passage ids you relied on.")
TOOLS = [
    {"name": "search_corpus",
     "description": "Search the workshop documents. Returns the 3 best passages, each with its id in "
                    "square brackets (document:paragraph). Search again with other words, or with a "
                    "part or bulletin number you found, when the passages do not settle the question.",
     "input_schema": {"type": "object", "required": ["query"],
                      "properties": {"query": {"type": "string"}}}},
    {"name": "read_document",
     "description": "Return one whole document. Pass the part of a passage id before the colon, "
                    "for example bulletin_sb12.",
     "input_schema": {"type": "object", "required": ["document"],
                      "properties": {"document": {"type": "string"}}}},
]

# --------------------------------------------------------------------------- #
# Text, chunks and the score
# --------------------------------------------------------------------------- #

# A token keeps its hyphen, so the part number BP-4410 stays ONE token. A
# tokenizer that cuts it into "bp" and "4410" makes every BP part look alike.
WORD = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOP = frozenset("a an and are as at be by can do does for from has have how i if in is it its me my "
                 "must of on or our should that the this to was we what when which will with you your".split())


def squash(text: str) -> str:
    """One line of plain text: no heading marks, single spaces."""
    return " ".join(text.replace("#", " ").split())


def words(text: str) -> list[str]:
    return [word for word in WORD.findall(text.lower()) if word not in STOP]


def terms(text: str) -> list[str]:
    """The terms BM25 counts. Two small decisions, both visible in the scores:
    plurals lose their "s" ("pads" finds "pad"), and an identifier also counts
    as its parts ("12-speed" is found by "12 speed" as well)."""
    def singular(word):
        if len(word) > 3 and word.endswith("ies"):
            return word[:-3] + "y"
        return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
    found = []
    for word in words(text):
        found.append(singular(word))
        if "-" in word or "." in word:
            found += [singular(part) for part in re.split(r"[-.]", word)]
    return found


def window_chunks(size: int, overlap: int) -> list[dict]:
    """FIXED-SIZE CHUNKS: every `size` words, wherever that falls. With an
    overlap the next chunk starts `overlap` words before the last one ended."""
    chunks = []
    for name, text in DOCS.items():
        all_words, start = squash(text).split(), 0
        while True:
            piece = " ".join(all_words[start:start + size])
            chunks.append({"id": f"{name}:{len(chunks)}", "doc": name, "text": piece, "indexed": piece})
            if start + size >= len(all_words):
                break
            start += size - overlap
    return chunks


def paragraph_chunks(context_line: bool = False) -> list[dict]:
    """STRUCTURE-AWARE CHUNKS: split at blank lines, so no sentence is cut. A
    heading stays with the paragraph right under it and is lost to the later
    paragraphs of its section, as with any blank-line splitter.

    context_line=True is CONTEXTUAL RETRIEVAL: the text that is INDEXED gets
    one line in front, "document title - section heading:". The chunk's own
    text is unchanged. Here the line is built by rule from the headings; step
    10 shows the request that has a model write it for documents without them."""
    chunks = []
    for name, text in DOCS.items():
        section = ""
        for number, paragraph in enumerate(text.split("\n\n")):
            if paragraph.startswith("## "):
                section = paragraph.splitlines()[0][3:].strip()
            body = squash(paragraph)
            lead = TITLES[name] + (f" - {section}" if section else "") + ": "
            chunks.append({"id": f"{name}:{number}", "doc": name, "text": body,
                           "indexed": lead + body if context_line else body})
    return chunks


def holds(chunk: dict, evidence: dict) -> bool:
    return chunk["doc"] == evidence["doc"] and squash(evidence["phrase"]) in chunk["text"]


def answerable(question: dict, chunks: list[dict]) -> bool:
    """THE SCORE OF A RETRIEVER, with no model involved: is every piece of
    evidence of this question inside the chunks we would send?"""
    return all(any(holds(chunk, evidence) for chunk in chunks) for evidence in question["evidence"])


def evidence_ranks(question: dict, ranked: list[dict]) -> str:
    """Where each piece of evidence sits in a ranking, e.g. '4' or '6+1'."""
    places = [next((str(place) for place, chunk in enumerate(ranked, 1) if holds(chunk, evidence)), "-")
              for evidence in question["evidence"]]
    return "+".join(places)


def hits(rank, k: int, kind: str | None = None) -> int:
    return sum(answerable(q, rank(q["text"])[:k]) for q in QUESTIONS if kind in (None, q["kind"]))


def by_kind(label: str, rank, k: int = TOP_K) -> list:
    """One table row: hits per kind of question, then the total."""
    cells = [f"{hits(rank, k, kind)}/{sum(q['kind'] == kind for q in QUESTIONS)}" for kind in KINDS]
    return [label] + cells + [f"{hits(rank, k)}/{len(QUESTIONS)}"]


# --------------------------------------------------------------------------- #
# Two retrievers and the fusion of their rankings
# --------------------------------------------------------------------------- #

class BM25:
    """LEXICAL SEARCH. A chunk scores on the question's terms that it contains:

        score = sum over terms of  idf(term) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average))
        idf(term) = ln(1 + (N - df + 0.5) / (df + 0.5))

    N chunks, df = how many contain the term, tf = how often this chunk does.
    idf makes a rare term worth more: with N = 129 a term in 2 chunks gets
    ln(1 + 127.5 / 2.5) = 3.95, a term in 60 chunks ln(1 + 69.5 / 60.5) = 0.76.
    k1 (1.5) flattens repeats: the tenth "brake" adds far less than the first.
    b (0.75) corrects for length: a long chunk holds more words by chance."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.counts = []
        for chunk in chunks:
            count: dict = {}
            for term in terms(chunk["indexed"]):
                count[term] = count.get(term, 0) + 1
            self.counts.append(count)
        self.df: dict = {}
        for count in self.counts:
            for term in count:
                self.df[term] = self.df.get(term, 0) + 1
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)

    def parts(self, query: str, position: int) -> list[tuple]:
        """(term, df, idf, tf, points) for each question term in one chunk."""
        rows = []
        for term in sorted(set(terms(query))):
            df, tf = self.df.get(term, 0), self.counts[position].get(term, 0)
            idf = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
            norm = 1 - self.b + self.b * self.lengths[position] / self.average
            rows.append((term, df, idf, tf, idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)))
        return rows

    def rank(self, query: str) -> list[dict]:
        scored = [(sum(row[4] for row in self.parts(query, position)), position)
                  for position in range(len(self.chunks))]
        # A chunk with no matching term scores 0 and is NOT returned at all.
        return [self.chunks[position] for score, position in sorted(scored, key=lambda s: (-s[0], s[1])) if score > 0]


# THE TOY EMBEDDING. A real embedding model is a trained network that turns a
# text into a few hundred to a few thousand numbers, so that texts with a close
# MEANING get close vectors. This lab runs with no such model, so it uses a
# stand-in with three hand-made properties that imitate what matters here:
#   1. Soft matching. A word is counted by its three-letter pieces, so
#      "squeaking" and "squeak", or "repainted" and "repaint", land close.
#   2. A little "meaning". Words in the same group of data/06_word_groups.json
#      ("refund" and "money", "guarantee" and "cover") share one extra feature.
#      A real model learns this from huge amounts of text; here it is 14 lists.
#   3. BLIND TO EXACT DIGITS, ON PURPOSE. Every digit becomes "#", so BP-4410
#      and BP-4401 look the same. This imitates a known weakness of dense
#      vectors (exact identifiers and codes); it is put in by hand, not measured.
# Each feature is hashed to one of DIM positions (crc32, so every run agrees).
# Do not read the vector column of this lesson as the quality of any real
# model. Read it as "a second ranking that fails on different questions".
DIM = 256
GROUP_OF = {word: group for group, members in GROUPS.items() for word in members}


def embed(text: str) -> list[float]:
    vector = [0.0] * DIM

    def add(feature: str, weight: float) -> None:
        number = zlib.crc32(feature.encode("utf-8"))
        vector[number % DIM] += weight if (number >> 16) & 1 else -weight

    for word in words(text):
        if word in GROUP_OF:
            add("group:" + GROUP_OF[word], 3.0)
        padded = "^" + re.sub(r"[0-9]", "#", word) + "$"
        for start in range(len(padded) - 2):
            add(padded[start:start + 3], 1.0)
    length = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / length for value in vector]     # length 1, so a dot product IS the cosine


class VectorIndex:
    """VECTOR SEARCH: embed every chunk once, embed the question, rank by cosine
    similarity. Unlike BM25 it returns EVERY chunk in some order: there is no
    'nothing matched', which is why a vector hit is never proof of relevance."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vectors = [embed(chunk["indexed"]) for chunk in chunks]

    def rank(self, query: str) -> list[dict]:
        q = embed(query)
        scored = [(sum(a * b for a, b in zip(q, vector)), position) for position, vector in enumerate(self.vectors)]
        return [self.chunks[position] for _, position in sorted(scored, key=lambda s: (-s[0], s[1]))]


def rrf(rankings: list[list[dict]], k: int = RRF_K, depth: int = WIDE) -> list[dict]:
    """RECIPROCAL RANK FUSION. Each ranking gives a chunk 1 / (k + its rank);
    the sums are sorted. Only RANKS are used, so a BM25 score of 11.3 and a
    cosine of 0.41 never have to be put on one scale."""
    points: dict = {}
    chunk_of: dict = {}
    for ranking in rankings:
        for place, chunk in enumerate(ranking[:depth], 1):
            points[chunk["id"]] = points.get(chunk["id"], 0.0) + 1 / (k + place)
            chunk_of[chunk["id"]] = chunk
    return [chunk_of[name] for name in sorted(points, key=lambda name: (-points[name], name))]


def hybrid(chunks: list[dict]):
    """BM25 and the vector index over the same chunks, fused. Returns the search function."""
    lexical, vectors = BM25(chunks), VectorIndex(chunks)
    return lambda query: rrf([lexical.rank(query), vectors.rank(query)])


# --------------------------------------------------------------------------- #
# The reranker and the search loop (the two places a model is in the loop)
# --------------------------------------------------------------------------- #

def rerank_prompt(question: str, candidates: list[dict]) -> str:
    listed = "\n".join(f"[{chunk['id']}] {chunk['indexed']}" for chunk in candidates)
    return f"Question: {question}\n\nPassages:\n{listed}"


def rerank(question: dict, candidates: list[dict]) -> tuple[list[dict], str]:
    """RETRIEVE WIDE, RERANK NARROW. The model reads the question next to all
    the candidates at once and orders them. It can use what no index has: it
    understands the question, and it can see that one passage names the part
    another passage describes."""
    recorded = SCRIPTED["rerank"].get(question["id"], [chunk["id"] for chunk in candidates])
    # On the Claude back end this request goes to SMALL_MODEL at low effort: the
    # request step 10 prints and the model step 6 prices. Thinking is on by
    # default there and counts toward max_tokens, hence RERANK_MAX. A local
    # model keeps its own model name and ignores effort.
    reply = chat([{"role": "user", "content": rerank_prompt(question["text"], candidates)}],
                 system=RERANK_SYSTEM, max_tokens=RERANK_MAX, temperature=0, effort="low",
                 model=SMALL_MODEL if current_provider() == "claude" else None,
                 output_schema=RERANK_SCHEMA, offline=json.dumps({"order": recorded}), extra=LOCAL)
    # DEFENSIVE PARSING. Do not trust the shape: take the candidate ids in the
    # order they appear in the reply, whatever surrounds them. Ids the model
    # invented are ignored; ids it forgot are appended in their old order. A
    # reply with no usable id at all changes nothing, and we say so.
    by_id = {chunk["id"]: chunk for chunk in candidates}
    named = [name for name in re.findall(r"[a-z0-9_]+:\d+", reply.text) if name in by_id]
    order = list(dict.fromkeys(named))
    note = "" if order else f"no usable ids in the reply (stop_reason={reply.stop_reason}); order kept"
    return [by_id[name] for name in order] + [c for c in candidates if c["id"] not in order], note


def search_loop(question: str, search, script: list, replay: bool, trace: bool = False):
    """AGENTIC SEARCH: the model gets two tools and decides what to look up
    next. Returns (the run, everything the tools handed back).
    replay=True plays the recorded tool calls on every back end; the tools, the
    token counts and the evidence check are real code either way."""
    seen: list[dict] = []

    def search_corpus(query: str = "") -> str:
        found = search(query)[:TOP_K]
        seen.extend(found)
        return "\n".join(f"[{chunk['id']}] {chunk['indexed']}" for chunk in found) or "No passage matched."

    def read_document(document: str = "") -> str:
        if document not in DOCS:
            # An error that teaches (lesson 4.2): say what IS valid.
            raise ValueError(f"No document named {document!r}. Documents: {', '.join(DOCS)}")
        seen.append({"id": document, "doc": document, "text": squash(DOCS[document])})
        return DOCS[document]

    run = run_agent(question, tools=TOOLS, system=AGENT_SYSTEM, max_turns=6, max_tokens=800,
                    handlers={"search_corpus": search_corpus, "read_document": read_document},
                    trace=trace, offline=Script(script), extra=LOCAL,
                    provider="offline" if replay else None)
    return run, seen


def one_shot_tokens(question: str, chunks: list[dict]) -> int:
    """Estimated tokens of ONE answering request: instructions, passages, question, a short answer."""
    return estimate_tokens(ANSWER_SYSTEM + question + "".join(chunk["indexed"] for chunk in chunks)) + ANSWER_OUT


# --------------------------------------------------------------------------- #
# The decision (step 9)
# --------------------------------------------------------------------------- #

# A RULE OF THUMB, NOT A LIMIT OF THE API. Anthropic's article on contextual
# retrieval (2024) says a knowledge base under about 200,000 tokens can simply
# go into the prompt, cached. Today's models take longer prompts, but "it
# fits" is not "it answers well" (lesson 3.1): move this line only after measuring.
WHOLE_CORPUS_LIMIT = 200_000
# How much more than retrieval you accept to pay per question for having no
# index, no chunking and no retrieval miss. A product decision.
WHOLE_CORPUS_PREMIUM = 5.0
LOOP_SHARE = 0.30          # from this share of reference-following questions, plan for the loop


def decide(profile: dict, rag_tokens: float, loop_tokens: float, loop_calls: float) -> dict:
    """Whole corpus in a cached prompt, one-shot retrieval, or a search loop.
    Costs are INPUT cost per question at list prices: arithmetic, not a bill."""
    corpus, per_day = profile["corpus_tokens"], profile["questions_per_day"]
    rag = pricing.cost_usd(PRICE_MODEL, input_tokens=round(rag_tokens))
    loop = pricing.cost_usd(PRICE_MODEL, input_tokens=round(loop_tokens))
    read = pricing.cost_usd(PRICE_MODEL, cache_read_tokens=corpus)
    write = pricing.cost_usd(PRICE_MODEL, cache_write_tokens=corpus)
    # A cache entry lives 5 minutes by default and each read renews it, so an
    # even 288 questions a day keep it warm. Below that every question finds
    # the cache expired and pays the WRITE price. (A 1-hour lifetime exists at
    # a higher write price; step 10.) A change to the corpus is one rewrite.
    warm = per_day >= 24 * 60 / 5
    whole = read + profile["changes_per_day"] * write / per_day if warm else write
    result = {"whole": whole if corpus <= WHOLE_CORPUS_LIMIT else None, "rag": rag, "loop": loop}
    size = ("too large to send whole" if corpus > WHOLE_CORPUS_LIMIT else
            "fits, but costs over 5x retrieval per question" + ("" if warm else " (the cache is cold)"))
    if corpus <= WHOLE_CORPUS_LIMIT and whole <= WHOLE_CORPUS_PREMIUM * rag:
        choice = "whole corpus, cached"
        why = "fits, and costs at most 5x retrieval per question: nothing to index, nothing to miss"
    elif profile["reference_share"] >= LOOP_SHARE and profile["max_model_calls"] >= loop_calls:
        choice = "search loop"
        why = (f"{size}; {profile['reference_share']:.0%} of questions follow a reference and the "
               f"caller can wait for about {loop_calls:.0f} model calls")
    elif profile["reference_share"] >= LOOP_SHARE:
        choice = "retrieval + rerank, loop as escalation"
        why = (f"{size}; {profile['reference_share']:.0%} follow a reference, but only "
               f"{profile['max_model_calls']} model calls fit the wait: answer fast, escalate the misses")
    else:
        choice = "retrieval + rerank"
        why = f"{size}; only {profile['reference_share']:.0%} of questions follow a reference"
    return dict(result, choice=choice, why=why)


def main() -> None:
    show.title("Lesson 10.6: Retrieval workbench")
    measured = {}     # numbers of this run, collected for step 11

    # ------------------------------------------------------------------ 1 --
    show.step("1. The corpus, the labelled questions, and a first pipeline that fails")
    corpus_tokens = sum(estimate_tokens(text) for text in DOCS.values())
    show.value("corpus", f"{len(DOCS)} documents, {sum(len(t.split()) for t in DOCS.values())} words, "
                         f"about {corpus_tokens} tokens")
    # A LABELLED QUESTION SET is what turns "the search feels fine" into a
    # number. Each question names its EVIDENCE: a phrase copied from a document.
    # The retriever passes a question when that phrase is in the chunks it
    # would send. No model is needed to score that, so it costs nothing to
    # rerun after every change. (Lesson 13.3 builds the fuller metrics; our
    # recall@k is its FULL recall@k.)
    rows = []
    for kind in KINDS:
        sample = next(q for q in QUESTIONS if q["kind"] == kind)
        rows.append([kind, sum(q["kind"] == kind for q in QUESTIONS), sample["text"],
                     " + ".join(e["doc"] for e in sample["evidence"])])
    show.table(rows, ["kind of question", "count", "example", "evidence is in"])
    # THE FIRST PIPELINE most teams build: cut every document into equal pieces,
    # embed them, send the 3 nearest to the model.
    naive_chunks = window_chunks(30, 0)
    naive = VectorIndex(naive_chunks).rank
    print()
    show.table([by_kind("30-word chunks, vector search, top 3", naive)], ["pipeline"] + KINDS + ["all"])
    measured["naive"] = hits(naive, TOP_K)
    whole = [q for q in QUESTIONS if answerable(q, naive_chunks)]
    cut = next(q for q in QUESTIONS if q not in whole)
    show.say(f"""
        {measured['naive']} of {len(QUESTIONS)} questions would get their evidence. For
        {len(QUESTIONS) - len(whole)} of them no ranking could have helped: the evidence is not
        inside ANY chunk, because a boundary fell in the middle of it. Example: "{cut['text']}"
        needs the phrase "{cut['evidence'][0]['phrase']}", and no 30-word piece holds all of it.
        The steps below fix one cause at a time and rescore after each.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Chunk size and overlap: what they do to recall, and what they cost")
    # Two numbers per setting. INTACT needs no retriever: for how many questions
    # does all the evidence survive the cutting? It is the ceiling of any
    # search over these chunks. RECALL@3 is what this retriever reaches.
    rows = []
    for size, overlap in [(15, 0), (15, 5), (30, 0), (30, 10), (60, 0), (60, 20), (120, 0), (240, 0)]:
        chunks = window_chunks(size, overlap)
        rank = VectorIndex(chunks).rank
        sent = sum(one_shot_tokens(q["text"], rank(q["text"])[:TOP_K]) for q in QUESTIONS) // len(QUESTIONS)
        rows.append([f"{size} words", overlap, len(chunks), sum(answerable(q, chunks) for q in QUESTIONS),
                     hits(rank, TOP_K), sent])
    paragraphs = paragraph_chunks()
    vector = VectorIndex(paragraphs).rank
    sent = sum(one_shot_tokens(q["text"], vector(q["text"])[:TOP_K]) for q in QUESTIONS) // len(QUESTIONS)
    rows.append(["by paragraph", "-", len(paragraphs), sum(answerable(q, paragraphs) for q in QUESTIONS),
                 hits(vector, TOP_K), sent])
    show.table(rows, ["chunk", "overlap", "chunks", f"intact (of {len(QUESTIONS)})", "recall@3", "tokens per question"])
    show.say("""
        Read the table in three passes. SMALL chunks split facts: at 15 words most of
        the evidence is cut in two. OVERLAP repairs that: compare the INTACT column
        of each pair of rows. Recall@3 does not always follow, because a fact that
        is whole still has to be ranked into the top 3, and that is the retriever's
        job. You pay for overlap with a larger index, since the repeated words are
        stored and searched twice. LARGE chunks keep every fact whole, but recall
        gains little from 60 words up while the tokens you send with every question
        keep growing: you are paying to send the neighbours of the passage you wanted.
    """)
    big = rows[6]      # the 120-word row, to compare with the paragraph row
    versus = "LOWER than" if rows[-1][4] < big[4] else "level with" if rows[-1][4] == big[4] else "higher than"
    show.say(f"""
        The last row cuts at blank lines instead of counting words. Nothing is ever
        split, each chunk is one complete statement (which matters when an answer
        must quote its source, lesson 10.7), and it is cheap: {rows[-1][5]} tokens per
        question against {big[5]} for 120-word windows. Its recall@3 is {versus}
        theirs ({rows[-1][4]} against {big[4]}). Read the large windows with this corpus in mind:
        the documents are short, so a 120-word window is close to a whole document
        ({big[2]} chunks for {len(DOCS)} documents), and that is not on offer when documents are
        long. The lesson continues with paragraphs and raises their recall in
        steps 3 to 5 without making them larger; step 5 gives a paragraph back
        the heading it was cut from.
    """)
    measured["paragraph_vector"] = hits(vector, TOP_K)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Lexical search: BM25 written out, next to the toy vector search")
    lexical = BM25(paragraphs)
    probe = [q for q in QUESTIONS if q["kind"] == "identifier"][1]
    best = lexical.rank(probe["text"])[0]
    show.value("question", probe["text"])
    show.value("BM25's best chunk", f"[{best['id']}] {best['text'][:60]}...")
    # The score of that chunk, term by term (see the formula in class BM25).
    position = paragraphs.index(best)
    show.table([[term, df, f"{idf:.2f}", tf, f"{points:.2f}"] for term, df, idf, tf, points in lexical.parts(probe["text"], position)],
               ["question term", "chunks with it", "idf", "times in this chunk", "points"])
    show.say(f"""
        The part number carries the score: it is in very few of the {len(paragraphs)} chunks,
        so its idf is high (it is counted whole and as its two parts, see terms()).
        "shelf" is in {lexical.df.get('shelf', 0)} chunks and is worth little. Lexical search
        matches the words on the page and nothing else. That is its strength on a
        part number and its weakness on a customer's own wording.
    """)
    show.table([by_kind("BM25, top 3", lexical.rank), by_kind("toy vectors, top 3", vector)],
               ["paragraph chunks"] + KINDS + ["all"])
    # The same question through the toy vectors, which see CN-1108 as CN-####.
    near = vector(probe["text"])[:TOP_K]
    show.note(f'Toy vectors, top 3 for "{probe["text"]}": ' + ", ".join(c["text"].split(":")[0] for c in near)
              + (". The right entry is among them." if answerable(probe, near) else
                 ". Near in wording, and none is the entry asked for: this ranking cannot tell the numbers apart."))
    show.note("The vector column is a hand-made stand-in (see THE TOY EMBEDDING in the code). The "
              "pattern is the real point: the two rankings fail on DIFFERENT kinds of question.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Hybrid search: reciprocal rank fusion of the two rankings")
    # A worked number first. k = 60 makes the steps between ranks small, so RRF
    # rewards AGREEMENT: tenth place in both lists beats first place in one.
    show.table([["rank 1 in one list, absent from the other", f"1/{RRF_K + 1}", f"{1 / (RRF_K + 1):.4f}"],
                ["rank 1 and rank 4", f"1/{RRF_K + 1} + 1/{RRF_K + 4}", f"{1 / (RRF_K + 1) + 1 / (RRF_K + 4):.4f}"],
                ["rank 10 in both lists", f"2/{RRF_K + 10}", f"{2 / (RRF_K + 10):.4f}"]],
               ["a chunk's places", "RRF points", "value"])
    fused = hybrid(paragraphs)
    rows = [[label, f"{hits(rank, TOP_K)}/{len(QUESTIONS)}", f"{hits(rank, WIDE)}/{len(QUESTIONS)}"]
            for label, rank in [("BM25", lexical.rank), ("toy vectors", vector), ("fused (RRF)", fused)]]
    print()
    show.table(rows, ["ranking", "recall@3", f"recall@{WIDE}"])
    measured["fused_3"], measured["fused_wide"] = hits(fused, TOP_K), hits(fused, WIDE)
    show.say(f"""
        Look at where the gain is. In the top 3 the fused ranking does not beat its
        halves ({measured['fused_3']} against {hits(lexical.rank, TOP_K)} and {hits(vector, TOP_K)}): a passage only one retriever found is pushed down by
        passages both found. In the top {WIDE} it holds the evidence for more questions
        than either ranking alone. So fusion is a CANDIDATE GENERATOR. It makes sure
        the right passage is somewhere in a short list; choosing the best three from
        that list is the reranker's job (step 6).
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Contextual retrieval: one line in front of each chunk before indexing")
    contextual = paragraph_chunks(context_line=True)
    probe = next(q for q in QUESTIONS if q["kind"] == "needs context")
    bare = next(chunk for chunk in contextual if holds(chunk, probe["evidence"][0]))
    show.value("question", probe["text"])
    show.value("the chunk as cut", bare["text"])
    show.value("the chunk as indexed", bare["indexed"])
    # "Replace it": replace WHAT? The paragraph was clear on the page, under its
    # heading. Cut out, it no longer says what it is about, and neither ranking
    # can match it to a question about brake fluid. The context line restores
    # what the cutting removed. It goes into BOTH indexes (BM25 and vectors).
    fused_ctx = hybrid(contextual)
    print()
    show.table([by_kind("fused, plain chunks, top 3", fused), by_kind("fused, with context line, top 3", fused_ctx),
                by_kind(f"fused, plain chunks, top {WIDE}", fused, WIDE),
                by_kind(f"fused, with context line, top {WIDE}", fused_ctx, WIDE)],
               ["index"] + KINDS + ["all"])
    measured["context_3"], measured["context_wide"] = hits(fused_ctx, TOP_K), hits(fused_ctx, WIDE)
    extra = sum(estimate_tokens(c["indexed"]) - estimate_tokens(c["text"]) for c in contextual) // len(contextual)
    show.say("""
        The "needs context" column is the one this fix is for. A line that says
        nothing ("this is a chunk from a document") buys nothing: the line must
        carry the words a question would use.
    """)
    # WHAT THIS STEP DOES NOT MEASURE. The line here copies the headings, so it
    # is free and holds exactly the words a question about that section uses.
    needs = [q for q in QUESTIONS if q["kind"] == "needs context"]
    show.note(f"In this lab the line is built by rule from the title and the section heading: no model "
              f"call, and about {extra} tokens per chunk in the index and in every prompt the chunk is sent "
              f"with. A line written by a model (step 10) is longer, about "
              f"{estimate_tokens(SCRIPTED['context_line_example'])} tokens in the recorded example and 50 to 100 "
              f"in Anthropic's article, and costs a pass over the corpus. Read the "
              f"{hits(fused_ctx, TOP_K, 'needs context')}/{len(needs)} as what a good line can repair, not as "
              "the score a model's line will reach.")
    # A CHECK ON THE CHOICE MADE IN STEP 2: the same fusion over 120-word windows.
    windows = hybrid(window_chunks(120, 0))
    per_q = {name: sum(one_shot_tokens(q["text"], rank(q["text"])[:TOP_K]) for q in QUESTIONS) // len(QUESTIONS)
            for name, rank in (("windows", windows), ("paragraphs", fused_ctx))}
    show.note(f"For comparison, fused search over 120-word windows puts the evidence of "
              f"{hits(windows, TOP_K)}/{len(QUESTIONS)} questions in the top 3, against {measured['context_3']} here, "
              f"at about {per_q['windows']} tokens per question against {per_q['paragraphs']}. With documents "
              "this short, a large window sends most of a document: recall bought with tokens (step 9 "
              "goes further and sends all of them). Run the same comparison on your own documents.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Reranking: retrieve wide, let a model choose the top 3")
    buried = [q for q in QUESTIONS if not answerable(q, fused_ctx(q["text"])[:TOP_K])
              and answerable(q, fused_ctx(q["text"])[:WIDE])]
    show.say(f"""
        {len(buried)} questions have their evidence in the top {WIDE} but not in the top {TOP_K}.
        Each one goes to the model with its {WIDE} candidates ({len(buried)} small requests on
        this back end). The model returns an order; code checks it and keeps the top {TOP_K}.
    """)
    final_top = {q["id"]: fused_ctx(q["text"])[:TOP_K] for q in QUESTIONS}
    rows, rerank_in = [], 0
    for q in buried:
        candidates = fused_ctx(q["text"])[:WIDE]
        ordered, note = rerank(q, candidates)
        final_top[q["id"]] = ordered[:TOP_K]
        rerank_in = max(rerank_in, estimate_tokens(RERANK_SYSTEM + rerank_prompt(q["text"], candidates)))
        rows.append([q["id"], q["kind"], evidence_ranks(q, candidates), evidence_ranks(q, ordered),
                     "yes" if answerable(q, ordered[:TOP_K]) else "NO", note or q["text"][:44]])
    show.table(rows, ["id", "kind", "evidence at rank", "after rerank", f"in top {TOP_K}", "question / note"])
    measured["rerank_3"] = sum(answerable(q, final_top[q["id"]]) for q in QUESTIONS)
    if any(row[4] == "NO" and row[1] == "two-hop" for row in rows):
        show.note("A two-hop row that says NO: the passage with the answer moved up, and the bike sheet "
                  "entry that names the part stayed outside the top 3. A passage that looks nothing "
                  "like an answer is easy to rank low, even for a model that reads all ten.")
    # The price of the LARGEST of these requests, with RERANK_OUT tokens for
    # the order. Thinking tokens are billed as output too and are left out.
    rerank_cost = pricing.cost_usd(SMALL_MODEL, input_tokens=rerank_in, output_tokens=RERANK_OUT)
    show.value("answerable from the top 3", f"{measured['context_3']} before reranking, {measured['rerank_3']} "
                                            f"after, of {len(QUESTIONS)}")
    show.value("largest rerank request", f"about {rerank_in} input tokens; on {SMALL_MODEL} that is ${rerank_cost:.5f} at "
                                         f"list prices ({pricing.PRICE_SNAPSHOT}), with {RERANK_OUT} output tokens "
                                         "assumed and thinking not counted")
    if current_provider() == "offline":
        show.note("Offline, the orders above are RECORDED EXAMPLES (illustrative, not a measurement). "
                  "The ranks before reranking and the check after it are computed.")
    show.note(f"Only the {len(buried)} questions that needed it were reranked here, so the {measured['rerank_3']} is a "
              f"best case. In production all {len(QUESTIONS)} pass the reranker, and it can also move a right "
              "passage OUT of the top 3: score the whole set before you ship one.")
    # WHAT ELSE THE NUMBERS LEAVE OUT. (1) The call adds a second model request
    # to every question: that is latency before the first word of the answer.
    # (2) WIDE is a dial: more candidates find more evidence and make the
    # request longer. (3) A two-hop question is only saved when BOTH passages
    # are among the candidates. The next step is for the rest.

    # ------------------------------------------------------------------ 7 --
    show.step("7. A search loop: the model looks up, reads, and looks up again")
    hop = next(q for q in QUESTIONS if q["kind"] == "two-hop")
    show.value("question", hop["text"])
    show.value("one-shot top 3", ", ".join(chunk["id"] for chunk in final_top[hop["id"]]))
    show.value("one shot lacks", ", ".join(e["doc"] for e in hop["evidence"]
                                           if not any(holds(c, e) for c in final_top[hop["id"]])) or "nothing")
    # ONE-SHOT RETRIEVAL can only match what the QUESTION says. The bike sheet
    # names a part number; what happened to that part is written in a bulletin
    # that mentions neither the bike nor the word "pads". No ranking of the
    # question's words can find it, however wide (it is not in the top 10
    # either). A loop reads the first passage, sees the part number and
    # searches for THAT. The model chooses each step; the harness runs the
    # tool and caps the turns (lesson 5.2).
    run, seen = search_loop(hop["text"], fused_ctx, SCRIPTED["loops"][hop["id"]], replay=False, trace=True)
    print()
    show.value("model calls", run.turns)
    show.value("tokens, input + output", f"{run.usage['input_tokens'] + run.usage['output_tokens']}"
               + (" estimated" if current_provider() == "offline" else "")
               + " (every call resends the history so far)")
    show.value("evidence gathered", "all of it" if answerable(hop, seen) else
               "NOT all of it: " + ", ".join(e["doc"] for e in hop["evidence"] if not any(holds(c, e) for c in seen)))
    if run.stopped_because != "end_turn":
        show.note(f"The loop stopped with '{run.stopped_because}', not a finished answer. A cap on "
                  "turns keeps the cost bounded; it does not finish the work. Compare with --offline.")
    elif not answerable(hop, seen):
        show.note("This model stopped searching before it had every passage, and answered. A loop "
                  "only helps when the model takes the second step: read its answer above against the "
                  "bulletin, then compare with --offline. Step 8 replays recorded runs for that reason.")
    # The bulletin matters more than the count: an answer built from the bike
    # sheet alone would name a pad that was WITHDRAWN. A missing second hop is
    # not always "not found". It can be a confident, outdated answer.

    # ------------------------------------------------------------------ 8 --
    show.step("8. One-shot retrieval against the loop, on the questions that are hard for one shot")
    hard = [q for q in QUESTIONS if q["kind"] in ("identifier", "two-hop")]
    show.note(f"{len(hard)} questions. "
              + ("Offline, the rerank orders of C and the tool calls of D are recorded examples, not "
                 "measurements. " if current_provider() == "offline" else
                 "C uses this back end's own rerank replies (step 6); D's tool calls are still replayed "
                 "from recorded examples. ")
              + "The tools, the token counts and the evidence check are real code. Row D shows what a "
                "loop reaches when the model takes every step; step 7 shows whether yours does.")
    loop_runs = {q["id"]: search_loop(q["text"], fused_ctx, SCRIPTED["loops"][q["id"]], replay=True) for q in hard}
    designs = [
        ("A  30-word chunks, vectors only", 1,
         lambda q: (naive(q["text"])[:TOP_K], one_shot_tokens(q["text"], naive(q["text"])[:TOP_K]))),
        ("B  paragraphs + context, fused", 1,
         lambda q: (fused_ctx(q["text"])[:TOP_K], one_shot_tokens(q["text"], fused_ctx(q["text"])[:TOP_K]))),
        ("C  B + model reranker", 2,
         lambda q: (final_top[q["id"]], one_shot_tokens(q["text"], final_top[q["id"]]) + RERANK_OUT
                    + estimate_tokens(RERANK_SYSTEM + rerank_prompt(q["text"], fused_ctx(q["text"])[:WIDE])))),
        ("D  search loop over B's index", None,
         lambda q: (loop_runs[q["id"]][1], sum(loop_runs[q["id"]][0].usage.values()))),
    ]
    rows, per_design = [], {}
    for label, calls, run_design in designs:
        results = {q["id"]: run_design(q) for q in hard}
        missed = {kind: sum(not answerable(q, results[q["id"]][0]) for q in hard if q["kind"] == kind)
                  for kind in ("identifier", "two-hop")}
        tokens = sum(result[1] for result in results.values()) / len(hard)
        calls = calls or sum(loop_runs[q["id"]][0].turns for q in hard) / len(hard)
        per_design[label[0]] = {"tokens": tokens, "calls": calls, "missed": sum(missed.values())}
        rows.append([label, f"{missed['identifier']} of {sum(q['kind'] == 'identifier' for q in hard)}",
                     f"{missed['two-hop']} of {sum(q['kind'] == 'two-hop' for q in hard)}",
                     f"{calls:.1f}", round(tokens)])
    show.table(rows, ["design", "identifier missed", "two-hop missed", "model calls", "tokens per question"])
    b, c, d = per_design["B"], per_design["C"], per_design["D"]
    show.say(f"""
        Design A loses the part numbers, B gets most of them back with BM25, and both
        lose most two-hop questions. The reranker (C) can rescue a two-hop question
        only when BOTH passages are among its {WIDE} candidates, and then it still has
        to recognise the passage that links them; it costs about {c['tokens'] / b['tokens']:.1f} times B's
        tokens. The loop (D) follows the reference instead of hoping for it, at
        {d['calls']:.1f} model calls and about {d['tokens'] / b['tokens']:.1f} times B's tokens per question.
    """)
    show.say(f"""
        Keep the scale in mind before you copy these counts. With {len(contextual)} chunks, the
        top {WIDE} are {WIDE / len(contextual):.0%} of the corpus, so a second hop lands among the
        candidates by luck fairly often. In a corpus of 100,000 chunks the same top
        {WIDE} are {100 * WIDE / 100_000:g} percent: C's rescue rate falls, the loop's does not. Token and
        call counts are estimates (four characters per token) from recorded runs.
    """)
    measured.update(hard=len(hard), b_missed=b["missed"], c_missed=c["missed"], d_missed=d["missed"],
                    loop_calls=d["calls"], loop_tokens=d["tokens"], rag_tokens=c["tokens"])

    # ------------------------------------------------------------------ 9 --
    show.step("9. Deciding: whole corpus in a cached prompt, retrieval, or a search loop")
    # The first question is not "which retriever" but "do I need one". Sending
    # the WHOLE corpus has no chunking, no index and no retrieval miss, and a
    # cached prefix is read at a small fraction of the input price (lesson 1.7).
    # THE BREAK-EVEN on cost: a cached corpus costs corpus_tokens x cache-read
    # price per question, retrieval costs its own tokens x input price. They
    # are equal when the corpus is (input price / cache-read price) times the
    # tokens retrieval sends.
    price = pricing.MODELS[PRICE_MODEL]
    ratio = price.input / price.cache_read
    show.value("prices for", f"{PRICE_MODEL}, list prices recorded {pricing.PRICE_SNAPSHOT}")
    per_question = round(measured["rag_tokens"])
    show.value("break-even corpus", f"{ratio:g} x {per_question} tokens = about {ratio * per_question:,.0f} tokens "
                                    "(cache warm; all of design C's tokens priced as input on this model)")
    rows, reasons = [], []
    for profile in SCRIPTED["profiles"]:
        if profile["corpus_tokens"] is None:          # the first profile is this lesson's corpus
            profile = dict(profile, corpus_tokens=corpus_tokens)
        verdict = decide(profile, measured["rag_tokens"], measured["loop_tokens"], measured["loop_calls"])
        rows.append([profile["name"], f"{profile['corpus_tokens']:,}", profile["questions_per_day"],
                     "n/a" if verdict["whole"] is None else f"${verdict['whole']:.4f}",
                     f"${verdict['rag']:.4f}", f"${verdict['loop']:.4f}", verdict["choice"]])
        reasons.append(f"{profile['name']}: {verdict['why']}.")
    show.table(rows, ["corpus", "tokens", "questions/day", "whole", "retrieval", "loop", "choice"])
    print()
    for reason in reasons:
        show.note(reason)
    show.say("""
        Dollar columns are input cost per question from the example profiles in
        data/06_scripted.json and this run's token estimates: arithmetic on recorded
        list prices, not measurements. Cost is one axis. The other two are in step 8
        (which questions each design misses) and in your product (how long a caller
        can wait). A corpus that changes all day adds a fourth: an index is a COPY
        and must be rebuilt as fast as the source changes; a loop over the live
        files, or the whole corpus read at request time, is always current.
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same pieces in Claude's products")
    show.note("Shapes only. Nothing in this step is sent.")
    # (a) EMBEDDINGS. Anthropic does not offer an embedding model. Its
    # documentation names Voyage AI as one provider (embedding models and
    # rerankers) and says to compare vendors. Two details from that page, which
    # is written for Voyage AI (look up the equivalents in your own provider's
    # documentation): embed chunks and questions with the matching `input_type`
    # ("document" / "query"), and check whether the vectors come normalised to
    # length 1 (then a dot product is the cosine, as in embed()).
    #
    # (b) THE CONTEXT LINE, written by a model. Anthropic's article on contextual
    # retrieval sends the whole document plus one chunk and asks for a short
    # line that places the chunk; the line (usually 50 to 100 tokens, it says)
    # is put in front of the chunk before BOTH indexes are built. The document
    # is the same for all of its chunks, so it is marked for the prompt cache.
    # THINKING. Claude Haiku 5.5 thinks by default, and thinking counts toward
    # max_tokens and is billed as output. With 120 tokens for the whole reply
    # that could end the request before the line is written, so this request
    # turns thinking off (this model accepts "disabled" at effort high or
    # below; the larger current models reject it). The cost below then holds.
    # If the lines come out poor, leave thinking on and raise max_tokens.
    show.data({
        "model": SMALL_MODEL, "max_tokens": 120, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": f"<document>\n{DOCS[bare['doc']][:60]} ...\n</document>",
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": f"<chunk>\n{bare['text'][:60]} ...\n</chunk>\nWrite one short line that "
                                     "places this chunk in the document, for search: which document, which "
                                     "section, and what words like 'it' refer to. Reply with the line only."},
        ]}]}, "One request of the context-writing pass (texts shortened here)")
    show.value("RECORDED EXAMPLE", SCRIPTED["context_line_example"] + "  (illustrative, not a measurement)")
    # A LIMIT THAT BITES HERE: a prefix shorter than the model's minimum is not
    # cached, and no error says so. The documentation gives 512 tokens for the
    # current models (older ones need more). Check the reply's usage: when
    # cache_creation_input_tokens and cache_read_input_tokens are BOTH 0,
    # nothing was cached. (A read count of 0 alone is also what the request
    # that writes the cache shows.)
    minimum = 512
    short = sum(estimate_tokens(text) < minimum for text in DOCS.values())
    pass_tokens = sum(estimate_tokens(DOCS[c["doc"]]) + estimate_tokens(c["text"]) + 50 for c in paragraphs)
    pass_cost = pricing.cost_usd(SMALL_MODEL, input_tokens=pass_tokens, output_tokens=CONTEXT_OUT * len(paragraphs),
                                 long_prompt=False)
    show.value("documents under 512 tokens", f"{short} of {len(DOCS)}: for these the cache marker does nothing")
    show.value("the pass, uncached", f"{len(paragraphs)} requests, about {pass_tokens:,} input tokens and {CONTEXT_OUT} "
                                     f"output tokens a line (assumed), ${pass_cost:.4f} on {SMALL_MODEL}; "
                                     f"${pass_cost * pricing.BATCH_DISCOUNT:.4f} as a batch")
    # The pass is offline work, so it fits the Message Batches API (lesson 2.3).
    # The docs say batch and cache discounts can stack, that cache hits inside
    # a batch are best-effort, and suggest the 1-hour cache lifetime there.
    #
    # (c) THE RERANKER as a Claude request with a JSON schema (structured
    # outputs, lesson 3.6): the request step 6 sends on the Claude back end.
    # Thinking is left on here (a two-hop question asks the model to connect
    # passages), so max_tokens leaves room for it and step 6's cost leaves it out.
    # The alternative is a dedicated reranker model from an embedding provider
    # (Voyage AI offers some). Such a model usually gives each passage its own
    # score against the question, so it cannot connect two passages. The pages
    # read for this lesson do not compare its price or speed with a Claude
    # request: measure cost, latency and recall on your own questions.
    request = claude_request([{"role": "user", "content": "Question: ...\n\nPassages:\n[bikes:1] ...\n[parts_brakes:3] ..."}],
                             system=RERANK_SYSTEM[:66] + " ...", output_schema=RERANK_SCHEMA, max_tokens=RERANK_MAX,
                             effort="low", model=SMALL_MODEL)
    show.data(request, "The rerank request as the Claude API receives it (texts shortened here)")
    # (d) THE WHOLE CORPUS, CACHED. The marker goes on the LAST block that stays
    # the same for every question; the question comes after it. Default
    # lifetime 5 minutes, renewed by every read; {"type": "ephemeral",
    # "ttl": "1h"} asks for one hour at a higher write price.
    request = claude_request([{"role": "user", "content": QUESTIONS[0]["text"]}], max_tokens=300, model=PRICE_MODEL,
                             system=[{"type": "text", "text": ANSWER_SYSTEM[:60] + " ..."},
                                     {"type": "text", "text": f"<documents> all {len(DOCS)} documents, about "
                                                              f"{corpus_tokens} tokens </documents>",
                                      "cache_control": {"type": "ephemeral"}}])
    show.data({"system": request["system"], "messages": request["messages"]}, "Whole corpus in a cached system prompt")
    first = pricing.cost_usd(PRICE_MODEL, cache_write_tokens=corpus_tokens)
    later = pricing.cost_usd(PRICE_MODEL, cache_read_tokens=corpus_tokens)
    show.value("this corpus, per question", f"${first:.4f} for the request that writes the cache, ${later:.5f} "
                                            f"for each one that reads it ({PRICE_MODEL})")
    # (e) THE SEARCH LOOP. Claude Code and the Agent SDK ship the tools of step
    # 7 for files: Read, Grep (built on ripgrep; by default it returns the
    # paths of matching files) and Glob (file names by pattern). There is no
    # index to build or to go stale: the files ARE the corpus. On macOS, Linux
    # and WSL, Claude Code leaves Grep and Glob out of its default tools and
    # searches with find and grep through Bash; naming them in the allowed
    # tools brings both back. `allowed_tools` approves these tools without a
    # prompt; it does not remove the others (lesson 6.3). If you already run a
    # search index, the Claude Code docs suggest offering it as an MCP tool.
    show.data({"allowed_tools": ["Read", "Grep", "Glob"], "cwd": "<folder that holds the workshop documents>",
               "system_prompt": "Answer from the files. Follow part and bulletin numbers before you answer."},
              "ClaudeAgentOptions(...) for a file-search loop")
    # (f) HANDING PASSAGES TO THE MODEL. Whichever design found them, send
    # passages as `search_result` blocks (source, title, content, and
    # citations.enabled, which is off by default), in the user message or in
    # the tool_result of your search tool. Lessons 3.7 and 10.7 use them.

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system")
    show.table([
        ["evidence intact after chunking", "no retriever can beat it", f"{len(whole)}/{len(QUESTIONS)} at 30 words, "
         f"{sum(answerable(q, paragraphs) for q in QUESTIONS)}/{len(QUESTIONS)} by paragraph"],
        [f"recall@{TOP_K} per kind of question", "the average hides the failing kind", f"{measured['naive']} -> "
         f"{measured['context_3']} -> {measured['rerank_3']} of {len(QUESTIONS)} (steps 1, 5, 6)"],
        [f"recall@{WIDE} of the candidate set", "the ceiling of any reranker", f"{measured['fused_wide']} -> "
         f"{measured['context_wide']} of {len(QUESTIONS)} (steps 4, 5)"],
        ["rank of the evidence, before and after rerank", "shows if the reranker earns its call", "table of step 6"],
        ["model calls and tokens per question", "latency and cost of the design", f"{measured['rag_tokens']:.0f} "
         f"tokens in 2 calls against {measured['loop_tokens']:.0f} in {measured['loop_calls']:.1f}"],
        ["index age against the source", "a stale index answers from a withdrawn fact", "not simulated here"],
    ], ["measure", "why", "in this run"])
    show.note(f"The {measured['rerank_3']} in the second row rests on "
              + ("recorded rerank orders" if current_provider() == "offline" else "this back end's rerank replies")
              + f", and the loop's {measured['loop_tokens']:.0f} tokens on recorded runs (on every back end). "
                "Both are examples of the method, not results to quote.")
    show.note("Keep the question set in version control and rerun it on every change to chunking, "
              "the embedding model, the fusion settings or the corpus. Lesson 13.3 turns it into an evaluation.")

    show.takeaways([
        "Score retrieval on its own, per kind of question: a labelled phrase that must be in the "
        "chunks you send. It needs no model, so you can rerun it after every change.",
        "Chunking sets the ceiling. Small chunks split facts, overlap repairs that at the price of "
        "a bigger index, large chunks send the neighbours. Cutting at the document's own "
        "boundaries splits no fact and keeps chunks cheap; a line that says where the chunk came "
        "from then restores what the cut removed.",
        "Lexical and vector search fail on different questions: exact identifiers against a "
        "customer's own wording. Fuse the two rankings for a wide candidate set, then let a "
        "reranker choose the few passages you send.",
        "One-shot retrieval matches only what the question says. When the answer sits behind a "
        "reference (a part number, a bulletin that replaces a manual), a search loop finds it, "
        "for several times the calls and tokens. A missed second hop can be a confident, outdated answer.",
        "First ask whether you need retrieval at all. A corpus that fits and is asked often is "
        "cheapest and most reliable whole, in a cached prompt. Embeddings come from a separate "
        "provider; the reranker, the context line and the loop are ordinary Claude requests.",
    ])

    # TRY THIS
    # --------
    # 1. In embed(), delete the re.sub that turns digits into "#" and run with
    #    --offline. The toy vectors now find most part numbers, and the two
    #    rankings in step 3 look more alike. What is left for fusion to add in
    #    step 4, and which column of step 3 does it still not repair?
    # 2. Set RRF_K = 1 and run with --offline. Rank 1 in one list now beats rank
    #    10 in both (the small table in step 4 shows the new points). Compare
    #    recall@3 and recall@10 with the k = 60 run, then count the questions
    #    step 6 still calls buried.
    # 3. Change WIDE to 5, then to 20, and run with --offline. Watch recall of
    #    the candidate set (steps 4 and 5), the size of the largest rerank
    #    request (step 6) and the two-hop misses of design C (step 8) move together.
    #    Experiments 2 and 3 change what a search returns, while the rerank
    #    orders and loops were recorded with the original settings: a new miss
    #    in design D means a recorded query no longer finds its passage.
    # 4. In data/06_scripted.json set "questions_per_day" of the supplier
    #    contracts to 400 and run with --offline: the cache stays warm and the
    #    choice flips. Then raise "changes_per_day" until it flips back (near 5).

if __name__ == "__main__":
    run_lesson(main)
