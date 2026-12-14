"""
Lesson 3.7: Grounded answers - cite the documents, say "not found", choose full context or retrieval

WHAT YOU WILL LEARN
-------------------
* How to write a request that answers ONLY from documents you supply, with a
  fixed sentence for "the documents do not say".
* How the Claude API's citations feature returns each claim together with the
  exact passage that supports it, and how to check those citations in code.
* What to do on a model that has no citations feature: quotes first, answer second.
* How to get one cited value per field, and why citations and JSON outputs
  cannot be combined.
* How to decide between sending whole documents (cached) and retrieving a few
  chunks, using corpus size, cost per query and how often the corpus changes.
* How to write a grounding record for every answer, so the not-found and
  rejected rates can be watched over time, and what to drop from it when the
  text itself may not be stored.

WHY IT MATTERS
--------------
A support assistant that states a wrong warranty period or invents a price is
worse than no assistant: the customer acts on it and the shop pays. Grounding
turns "the model said so" into "this sentence of this document says so", which a
reviewer, an auditor or the customer can check. The "not found" path matters as
much as the citations: a model that is not allowed to say "I do not know" tends
to fill the gap with something plausible.

HOW TO RUN
----------
    python run.py 3.7                    quotes-first fallback on your local model
    python run.py 3.7 --offline          scripted replies, same output every run
    python run.py 3.7 --provider claude  sends the citation requests to Claude

WORDS USED
----------
grounding     Restricting an answer to supplied text instead of the model's memory.
citation      A pointer from a claim to the passage that supports it. On the Claude
              API it is data: document number, position, and the quoted text.
corpus        All the documents the assistant may be asked about.
chunk         A piece of a document: the unit that is retrieved and cited.
retrieval     Searching the corpus for the few chunks that match a question and
              sending only those (often called RAG, retrieval-augmented generation).
prompt cache  The API remembering a request prefix so repeats cost far less (lesson 1.7).
sentinel      A fixed marker word that code can test for exactly, here NOT_FOUND.
grounding record  One log line per answer: which sources were sent, which were
              cited, the checker's verdict. The question and answer text may be
              stored with it only where your data policy allows that.
keyed hash    A fingerprint of a text made with a secret key: equal texts match, and
              without the key nobody can test guesses against it (lesson 11.2).
"""

# --- Standard opening of every lesson ---------------------------------------
import hashlib
import hmac
import json
import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (ROOT, chat, claude_model, claude_request, current_provider, estimate_tokens,  # noqa: E402
                 pricing, run_lesson, show)

DATA = Path(__file__).resolve().parent / "data"
OUT = ROOT / ".lab_output" / "lesson_3_7"   # step 9 writes its log here, overwritten each run
LOG_HASH_KEY = b"lab-demo-key-not-a-secret"  # step 9; a real key comes from a secret store

# SOURCES (product facts in this lesson)
#   https://platform.claude.com/docs/en/build-with-claude/citations
#   https://platform.claude.com/docs/en/build-with-claude/search-results
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching

# The documents: (id, title, file). Original text written for this lab.
POLICY_FILES = [
    ("warranty", "Warranty policy", "07_policy_warranty.txt"),
    ("returns", "Returns policy", "07_policy_returns.txt"),
    ("service_pricing", "Service price list", "07_policy_service_pricing.txt"),
]

# THE NOT-FOUND ANSWER IS PART OF THE CONTRACT, not an afterthought. Fixing the
# exact wording lets code recognise it with a string comparison, show the customer
# a consistent message, and count how often it happens (a rising count means the
# documents have a gap worth filling).
NOT_FOUND = "I could not find that in the workshop documents."

# The three parts of a grounding instruction, in the order they appear below:
#   1. ONLY THESE DOCUMENTS. Without it the model mixes in what it remembers about
#      bicycles in general, and you cannot tell which sentence came from where.
#   2. PERMISSION TO SAY "NOT FOUND". A model pressed to answer fills gaps. Saying
#      plainly that the not-found reply is correct and expected removes the pressure.
#   3. THE EXACT NOT-FOUND SENTENCE, so the reply can be recognised by code.
# These reduce invented answers; they do not eliminate them, which is why the
# checkers further down exist.
GROUNDING_RULES = (
    "You answer customer questions for the Spoke & Sprocket bicycle workshop.\n"
    "Use only the supplied documents. Do not use general knowledge about bicycles, "
    "shops or prices.\n"
    "If the documents do not contain the answer, reply with exactly this sentence "
    f"and nothing else: {NOT_FOUND}\n"
    "That reply is correct and expected whenever the documents are silent. Do not guess."
)

# The same contract for a model with no citations feature (step 5). Asking for the
# quotes BEFORE the answer makes the model find its evidence first and then write
# only from it. The sentinel word replaces the sentence because a single unusual
# word is the easiest thing for code to detect exactly.
SENTINEL = "NOT_FOUND"
FALLBACK_RULES = (
    "You answer customer questions for the Spoke & Sprocket bicycle workshop.\n"
    "Use only the documents in the user message. Do not use anything else you know.\n\n"
    "Reply in exactly one of these two forms.\n\n"
    "Form 1, when the documents contain the answer:\n"
    '<quote doc="DOCUMENT_ID">one sentence copied word for word from that document</quote>\n'
    "(one quote line for each sentence you rely on)\n"
    "<answer>a short answer that says only what the quotes say</answer>\n\n"
    f"Form 2, when the documents do not contain the answer: the single word {SENTINEL}\n\n"
    "Form 2 is a correct and expected reply. Never guess."
)


def load_documents() -> list[dict]:
    """Read the policy files into [{"id", "title", "text"}, ...]."""
    documents = []
    for doc_id, title, filename in POLICY_FILES:
        text = (DATA / filename).read_text(encoding="utf-8").strip()
        documents.append({"id": doc_id, "title": title, "text": text})
    return documents


def document_blocks(documents: list[dict]) -> list[dict]:
    """Turn the documents into `document` content blocks with citations switched on."""
    blocks = []
    for document in documents:
        blocks.append({
            "type": "document",
            # SOURCE says where the content comes from. "text" + "text/plain" is plain
            # text sent inline. The other source types are listed in step 2.
            "source": {"type": "text", "media_type": "text/plain", "data": document["text"]},
            # `title` and `context` are shown to the model but can NOT be cited: only
            # text inside `source` can. `context` is the place for metadata.
            "title": document["title"],
            "context": "Workshop handbook, 2026 edition.",
            # Citations are enabled PER DOCUMENT, and it is all or nothing: a request
            # that mixes enabled and not-enabled documents is rejected.
            "citations": {"enabled": True},
        })
    # CACHE BREAKPOINT. `cache_control` asks the API to remember the request prefix
    # up to and including this block (the system prompt and all three documents).
    # "ephemeral" means a short-lived entry (5 minutes by default; step 8 says more).
    # It goes on the LAST SHARED block. The question comes after it, so every
    # question reuses the same cached prefix. Put the marker after the question
    # instead and each request writes its own cache entry that nothing ever reads.
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    return blocks


def verify_reply(content: list[dict], documents=(), search_results=()) -> dict:
    """Check a cited reply against the sources that were sent. Returns a verdict:
    {"status": "grounded" | "not_found" | "rejected", "problems": [...], "citations": n}.

    WHY CHECK AT ALL? The API guarantees that a citation points at real text in the
    documents OF THAT REQUEST. It does not guarantee (a) that every sentence of the
    answer is cited, (b) that the model said "not found" when it should have, or
    (c) that YOUR copy of the document is still the one that was sent. All three
    are your code's job, and all three are cheap string checks."""
    problems = []
    citation_count = 0
    for block in content:
        if block.get("type") != "text":
            continue
        citations = block.get("citations") or []
        if not citations:
            # UNCITED TEXT. The reply is a list of text blocks; glue such as
            # "According to the policy, " carries no citation and that is normal.
            # Our rule is deliberately strict and simple: uncited text that contains
            # a digit or runs past 12 words is treated as a factual claim nobody can
            # trace. How strict to be is a product decision.
            text = block.get("text", "")
            if any(ch.isdigit() for ch in text) or len(text.split()) > 12:
                problems.append(f"unsupported claim (no citation): {text.strip()!r}")
            continue
        for citation in citations:
            citation_count += 1
            kind = citation.get("type")
            try:
                if kind == "char_location":
                    # Plain-text documents: a character range. Indices count from 0
                    # and the end is EXCLUSIVE, exactly like a Python slice, so the
                    # check is one line. `document_index` counts the document blocks
                    # of the whole request from 0.
                    source = documents[citation["document_index"]]["text"]
                    actual = source[citation["start_char_index"]:citation["end_char_index"]]
                elif kind == "search_result_location":
                    # Search results (step 7): a range of the result's content
                    # blocks, from 0, end exclusive. The block is the smallest unit.
                    # The documentation describes `cited_text` as the text of those
                    # blocks concatenated; with one block per result, as here, it is
                    # simply that block's text.
                    result = search_results[citation["search_result_index"]]
                    cited_blocks = result["content"][citation["start_block_index"]:citation["end_block_index"]]
                    actual = "".join(part["text"] for part in cited_blocks)
                else:
                    problems.append(f"this checker cannot verify a {kind} citation")
                    continue
            except (KeyError, IndexError, TypeError):
                problems.append(f"citation points outside the sources that were sent: {kind}")
                continue
            if actual != citation.get("cited_text"):
                problems.append(f"citation mismatch: the source at that position reads {actual[:50]!r}")

    whole_text = "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
    said_not_found = NOT_FOUND in whole_text
    if said_not_found and (whole_text != NOT_FOUND or citation_count):
        # A not-found answer must be ONLY the sentence. "I could not find that, but
        # usually shops charge..." is the gap-filling we are trying to prevent.
        problems.append("the not-found sentence is mixed with other claims")
    if not said_not_found and citation_count == 0:
        problems.append("the answer has no citations at all")
    if problems:
        status = "rejected"
    else:
        status = "not_found" if said_not_found else "grounded"
    return {"status": status, "problems": problems, "citations": citation_count}


def print_with_footnotes(content: list[dict]) -> None:
    """Show a cited reply the way a product would: answer text with [n] markers,
    then the quoted source for each marker."""
    answer, notes = "", []
    for block in content:
        if block.get("type") != "text":
            continue
        answer += block.get("text", "")
        for citation in block.get("citations") or []:
            notes.append(citation)
            answer += f" [{len(notes)}]"
    show.block({"type": "text", "text": answer})
    for number, citation in enumerate(notes, 1):
        if citation.get("type") == "char_location":
            where = (f"{citation.get('document_title')}, characters "
                     f"{citation.get('start_char_index')}-{citation.get('end_char_index')}")
        else:
            where = f"{citation.get('title')} ({citation.get('source')})"
        quoted = str(citation.get("cited_text", "")).strip()
        print(textwrap.fill(f'[{number}] {where}: "{quoted}"', show.WIDTH,
                            initial_indent="      ", subsequent_indent="          "))


def report(verdict: dict, expected: str = "") -> None:
    """Print a verdict from either checker, next to the outcome we hoped for."""
    hoped = f"   (expected {expected.upper()})" if expected else ""
    show.value("checker verdict", verdict["status"].upper() + hoped)
    for problem in verdict["problems"]:
        show.note(problem)


def parse_field_lines(content: list[dict], wanted: list[str]) -> dict:
    """Turn a "field: value" reply into {field: {"value", "citations"}} (step 6)."""
    # Rebuild the lines. A line can be spread over several text blocks (the field
    # name in an uncited block, the value in a cited one), so each block's citations
    # are attached to every line that contains part of its text.
    lines = [{"text": "", "citations": []}]
    for block in content:
        if block.get("type") != "text":
            continue
        for position, piece in enumerate(block.get("text", "").split("\n")):
            if position > 0:                      # a newline: start the next line
                lines.append({"text": "", "citations": []})
            if piece:
                lines[-1]["text"] += piece
                lines[-1]["citations"] += block.get("citations") or []
    # Split each line at its first colon; ignore lines that are not one of our fields.
    fields = {}
    for line in lines:
        name, colon, value = line["text"].partition(":")
        if colon and name.strip() in wanted:
            fields[name.strip()] = {"value": value.strip(), "citations": line["citations"]}
    return fields


def tagged_sources(sources: list[dict], question: str) -> str:
    """The user message for the quotes-first fallback: every source inside its own
    tag with an id the model must name, then the question. Tags keep document text
    apart from instructions (lesson 3.5). Documents first, question last."""
    parts = ["<documents>"]
    for source in sources:
        parts.append(f'<document id="{source["id"]}" title="{source["title"]}">\n{source["text"]}\n</document>')
    parts.append("</documents>")
    return "\n".join(parts) + f"\n\nQuestion: {question}"


def squeeze(text: str) -> str:
    """Collapse runs of spaces and line breaks, so a quote that was re-wrapped still
    matches, and undo the "&amp;" that some models write for "&" inside tags."""
    return " ".join(text.replace("&amp;", "&").split())


def check_quotes(reply_text: str, sources: list[dict]) -> dict:
    """The fallback's checker. Same verdict shape as verify_reply().

    It proves that each quote EXISTS word for word in the document it names. It
    cannot prove that the answer follows from the quotes: that takes an evaluation
    set with known answers (lesson 7.1). Still, an altered or made-up quote is the
    failure the API feature rules out and a prompt cannot, and this catches it."""
    if reply_text.strip(" \n.`*\"'") == SENTINEL:        # the bare word, give or take punctuation
        return {"status": "not_found", "problems": [], "quotes": 0, "verbatim": 0}
    texts = {source["id"]: squeeze(source["text"]) for source in sources}
    quotes = re.findall(r'<quote doc="([^"]*)">(.*?)</quote>', reply_text, re.DOTALL)
    problems, verbatim = [], 0
    for doc_id, quote in quotes:
        quote = squeeze(quote)
        if doc_id not in texts:
            problems.append(f'a quote names a document that was not sent: "{doc_id}"')
        elif len(quote.split()) < 4:
            problems.append(f"a quote is too short to support anything: {quote!r}")
        elif quote not in texts[doc_id]:
            problems.append(f"a quote is not in '{doc_id}' word for word: {quote[:60]!r}")
        else:
            verbatim += 1
    if SENTINEL in reply_text:
        problems.append(f"{SENTINEL} is mixed with other text")
    if not quotes:
        problems.append("no quotes, so nothing supports the answer")
    if not re.search(r"<answer>.*?</answer>", reply_text, re.DOTALL):
        problems.append("no <answer> section")
    return {"status": "rejected" if problems else "grounded", "problems": problems,
            "quotes": len(quotes), "verbatim": verbatim}


# Words too common to tell one chunk from another; the retriever ignores them.
STOPWORDS = set("a an and are be been by can do does for get has have how i if in is it "
                "its me my of on or that the this to was we what when which with you your".split())


def content_words(text: str) -> set[str]:
    """The distinct lowercase words of a text, minus the stopwords."""
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS}


def make_chunks(documents: list[dict]) -> list[dict]:
    """CHUNKING: cut each document into paragraphs. This is the first place a
    retrieval system can fail: chunks that are too small lose their context (a
    price without the service it belongs to), chunks that are too large dilute the
    match and cost tokens."""
    chunks = []
    for document in documents:
        for number, paragraph in enumerate(document["text"].split("\n\n"), 1):
            chunks.append({"id": f"{document['id']}#{number}", "source": f"kb://{document['id']}#{number}",
                           "title": document["title"], "text": paragraph.strip()})
    return chunks


def retrieve(question: str, chunks: list[dict], top_k: int = 2) -> list[tuple[int, dict]]:
    """MATCHING: score each chunk by how many of the question's words it contains
    and keep the best `top_k`. This is the second place to fail. Word matching
    finds exact terms and misses paraphrases; matching by meaning (embeddings)
    finds paraphrases and can miss exact part numbers. Production systems often
    combine the two (lesson 10.6 builds both). Whatever the method, a chunk that is
    not returned does not exist as far as the model is concerned."""
    wanted = content_words(question)
    scored = [(len(wanted & content_words(chunk["text"])), chunk) for chunk in chunks]
    scored = [pair for pair in scored if pair[0] > 0]
    scored.sort(key=lambda pair: pair[0], reverse=True)    # ties keep document order
    return scored[:top_k]


# --- Numbers for the decision in step 8. All four are assumptions you can edit. ---
ROOM_FOR_THE_REST = 2_000       # tokens kept free for system prompt, question and answer
RETRIEVED_TOKENS = 4 * 400      # retrieval sends the top 4 chunks of about 400 tokens
MIN_CACHEABLE_TOKENS = 512      # shortest prefix the newest Claude models will cache;
                                # shorter prefixes are silently not cached (no error).
                                # Model-dependent: check the prompt caching documentation.
COST_TOLERANCE = 3.0            # OUR product choice: we accept paying up to 3x the
                                # retrieval price per query to send everything, because
                                # full context cannot miss a passage and needs no index.


def context_strategy(profile: dict, price) -> dict:
    """Compare three ways to give a corpus to the model, per query, input side only
    (the answer costs the same on all three, so it is left out). `price` is one
    entry of pricing.MODELS: dollars per million input and cache-read tokens, and
    the model's context window."""
    corpus = profile["corpus_tokens"]
    queries = profile["queries_per_day"]
    changes = profile["changes_per_day"]
    per_token = price.input / 1_000_000

    # 1. FULL CONTEXT, NO CACHE: every query pays for the whole corpus.
    full = corpus * per_token
    # 2. RETRIEVAL: every query pays for a few chunks. NOT in this number: building
    #    and hosting the index, keeping it in step with the documents, and the
    #    answers lost to retrieval misses.
    retrieval = min(corpus, RETRIEVED_TOKENS) * per_token
    # 3. FULL CONTEXT, CACHED: the first query after a change WRITES the cache (dearer
    #    than normal input), later ones READ it (a small fraction of the price).
    #    Two things keep a cache cold. (a) The cache is a PREFIX match: any edit to
    #    any document changes the prefix and the next query pays the write again.
    #    (b) Entries expire: 5 minutes by default, 1 hour for a higher write price,
    #    and each read restarts the clock. Traffic sparser than one query an hour
    #    finds the entry expired every time. We use the AVERAGE gap between queries,
    #    a simplification: real traffic comes in bursts, so look at the real gaps.
    gap_minutes = 24 * 60 / queries
    if gap_minutes < 5:
        write_multiplier = pricing.CACHE_WRITE_5M
    elif gap_minutes <= 60:
        write_multiplier = pricing.CACHE_WRITE_1H
    else:
        write_multiplier = None
    writes = min(queries, 1 + changes)            # per day: one to start, one per change
    # No cache figure (None) when the entry always expires, the prefix is too short
    # to cache, or every query would be a write: then caching only adds the surcharge.
    cached = None
    if write_multiplier and corpus >= MIN_CACHEABLE_TOKENS and writes < queries:
        reads = queries - writes
        cached = (writes * corpus * per_token * write_multiplier
                  + reads * corpus * price.cache_read / 1_000_000) / queries

    # THE DECISION, in order: does it fit; if it does, is sending everything within
    # our cost tolerance of retrieving; otherwise retrieve.
    fits = corpus + ROOM_FOR_THE_REST <= price.context_window
    best_full = min(full, cached) if cached is not None else full
    if not fits:
        choice = "retrieval"
        reason = f"{corpus:,} tokens do not fit a {price.context_window:,}-token window."
    elif best_full <= COST_TOLERANCE * retrieval:
        if cached is not None and cached < full:
            choice = "full context, cached"
            reason = (f"It fits, and with a warm cache the whole corpus costs {cached / retrieval:.2f}x "
                      "what retrieval would.")
        else:
            choice = "full context"
            reason = "It is so small that retrieval would send about the same number of tokens."
    elif cached is None:
        choice = "retrieval"
        reason = (f"It fits, but the cache is always cold (asked every {gap_minutes:.0f} minutes, changed "
                  f"{changes:g} times a day), so each query would pay for all {corpus:,} tokens. "
                  "Retrieve chunks, or fetch the one record on demand with a tool.")
    else:
        choice = "retrieval"
        reason = f"It fits, but even cached it costs {best_full / retrieval:.0f}x retrieval per query."
    return {"fits": fits, "full": full, "cached": cached, "retrieval": retrieval,
            "choice": choice, "reason": reason}


def shorten(value, keep: int = 40):
    """A copy of a request with long strings (over twice `keep` characters) cut
    short. For printing only: the request that is sent always carries the full text."""
    if isinstance(value, dict):
        return {key: shorten(item, keep) for key, item in value.items()}
    if isinstance(value, list):
        return [shorten(item, keep) for item in value]
    if isinstance(value, str) and len(value) > 2 * keep:
        return value[:keep] + f"... [{len(value)} characters in all]"
    return value


def claude_or_recorded(messages: list[dict], recorded: list[dict],
                       send: bool = True) -> tuple[list[dict], dict | None]:
    """Of the lab's three back ends only Claude has the citations feature. On the
    claude back end, send the request and return the real reply's content and usage.
    On the other back ends, return a recorded example in the documented shape, and
    say so. (Claude's thinking counts against max_tokens, so leave room for it. A
    reply cut off at the limit ends with stop_reason "max_tokens"; we print a warning.)
    send=False uses the recorded reply on Claude too (the cost gate said no)."""
    if current_provider() == "claude" and send:
        reply = chat(messages, system=GROUNDING_RULES, max_tokens=1024, offline=recorded)
        show.note(f"Live reply from Claude (stop_reason={reply.stop_reason}).")
        if reply.stop_reason != "end_turn":
            # The checker below looks at citations, not at stop_reason, so a reply
            # that was cut off mid-answer could still pass it. Say so here.
            show.note("The reply did not end normally (it may be cut off). Do not show it, "
                      "even if the checker passes what is there.")
        return reply.content, reply.usage
    show.note("RECORDED EXAMPLE in the documented reply shape: illustrative, not a "
              "measurement. " + ("Answer yes at the cost question to send it for real." if not send
                                 else "Use --provider claude to send this request for real."))
    return recorded, None


def cited_ids(reply, sent: list[str]) -> list[str]:
    """The ids of the sources a reply cites. `sent` lists the ids of the sources in
    request order. A cited reply (list of blocks) names them by position:
    `document_index` or `search_result_index`, from 0. A quotes-first reply (a
    string) names them in doc="...". A position with no source behind it is kept,
    marked "?", so the log shows it."""
    if isinstance(reply, str):
        return sorted(set(re.findall(r'<quote doc="([^"]*)">', reply)))
    ids = set()
    for block in reply:
        for citation in block.get("citations") or []:
            index = citation.get("search_result_index", citation.get("document_index"))
            ids.add(sent[index] if isinstance(index, int) and 0 <= index < len(sent) else f"{index}?")
    return sorted(ids)


def grounding_record(answer_id: str, question: str, path: str, sent: list[str], reply, verdict: dict) -> dict:
    """One log line per answer (step 9). The checker already decided; this writes
    the decision down so it can be counted later instead of only printed once."""
    text = reply if isinstance(reply, str) else "".join(
        block.get("text", "") for block in reply if block.get("type") == "text")
    cited = cited_ids(reply, sent)
    status = verdict["status"]
    return {
        "answer_id": answer_id,
        "path": path,                            # "citations" (API feature) or "quotes" (prompt)
        "sent": sent,                            # what the model was given
        "cited": cited,                          # what it said it used
        "cited_not_sent": sorted(set(cited) - set(sent)),
        "status": status,
        # Did the evidence check out? None (null in JSON) for a not-found reply: it
        # quotes nothing, so there was nothing to verify.
        "verified": None if status == "not_found" else status == "grounded",
        "problems": len(verdict["problems"]),
        "question": question,                    # CONTENT: dropped in the strict profile
        "answer": text.strip(),                  # CONTENT: dropped in the strict profile
    }


def metadata_only(record: dict) -> dict:
    """The same record when prompts and answers may not be stored. Each text becomes
    a length and a keyed hash: equal questions still group together, and the text is
    gone. The KEY matters: these texts are short and easy to guess, and anyone can
    run a plain hash over a list of guesses and compare (lesson 11.2 does it)."""
    kept = {key: value for key, value in record.items() if key not in ("question", "answer")}
    for key in ("question", "answer"):
        digest = hmac.new(LOG_HASH_KEY, record[key].encode("utf-8"), hashlib.sha256).hexdigest()
        kept[f"{key}_hash"] = digest[:16]
        kept[f"{key}_chars"] = len(record[key])
    return kept


def main() -> None:
    show.title("Lesson 3.7: Grounded answers, citations and the retrieval decision")
    documents = load_documents()
    recorded = json.loads((DATA / "07_recorded_replies.json").read_text(encoding="utf-8"))
    log = []                    # one grounding record per checked answer (step 9)
    doc_ids = [document["id"] for document in documents]

    # ------------------------------------------------------------------ 1 --
    show.step("1. The documents and the grounding rules")
    show.table([[d["id"], d["title"], len(d["text"]), estimate_tokens(d["text"])] for d in documents],
               ["id", "title", "characters", "tokens (rough)"])
    print()
    show.block({"type": "text", "text": GROUNDING_RULES})
    print()
    show.say("""
        Three parts: only these documents, permission to say the documents are
        silent, and the exact sentence to use when they are. Leave out the second
        or third and a model that cannot find the answer will write one.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The request with citations switched on (Claude API)")
    # ORDER: documents first, question last, as in the documented examples. It also
    # puts the part that never changes at the front, which the cache needs.
    question = "How long is the frame warranty, and what makes it void?"
    blocks = document_blocks(documents)
    messages = [{"role": "user", "content": blocks + [{"type": "text", "text": question}]}]
    # `claude_request` builds the exact keyword arguments for the Claude API without
    # sending anything. What is NOT in it matters too: no `output_config.format`.
    # Citations and structured outputs cannot share a request (see step 6).
    show.data(shorten(claude_request(messages, system=GROUNDING_RULES, max_tokens=1024)),
              "messages.create(...) arguments, long strings shortened for display")
    # COST GATE. On Claude, steps 3 to 7 send up to 8 requests (4 with citations
    # at 1,024 output tokens, 4 plain ones at 800), most carrying all the documents. At
    # that ceiling it passes ten cents, so ask first. A "no" (or nobody at the
    # keyboard) uses the recorded replies, as on the other back ends without
    # citations, and the scripted replies for the two plain requests.
    send = True
    fallback = None            # provider override for the plain requests of steps 5 and 7
    if current_provider() == "claude":
        ceiling = "check the price of your model"
        if claude_model() in pricing.MODELS:
            dollars = pricing.cost_usd(claude_model(), input_tokens=8 * 1_200,
                                       output_tokens=4 * 1024 + 4 * 800)
            ceiling = f"at most about ${dollars:.2f}"
        send = show.confirm(f"Steps 3 to 7 send up to 8 requests to {claude_model()} with the three "
                            f"documents ({ceiling} at list price if every reply hits max_tokens) - send them?")
        if not send:
            fallback = "offline"
            show.note("Not sent. Recorded and scripted replies are used instead.")
    # THREE KINDS OF DOCUMENT SOURCE decide how the text is cut into citable pieces
    # ("chunked") and what a citation looks like. Use `content` when a sentence is
    # the wrong unit: bullet lists, transcripts, your own chunks. A scanned PDF with
    # no text layer cannot be cited at all: Claude cites text, not images. Text and
    # PDF sources can also be a {"type": "file", "file_id": ...} reference to an
    # upload (Files API, lesson 2.4; not offered on Amazon Bedrock or Google Vertex
    # AI). Citations work together with prompt caching, token counting and batches.
    # They are not available on Managed Agents.
    show.table([
        ["text (plain text)", "sentences", "char_location", "characters, from 0"],
        ["base64 or url (PDF)", "sentences", "page_location", "pages, from 1"],
        ["content (blocks)", "your own blocks", "content_block_location", "blocks, from 0"],
    ], ["source type", "cut into", "citation type", "position, end exclusive"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. A cited reply: read it, verify it, show it")
    # With citations on, the reply can be SEVERAL text blocks. A block that makes a
    # claim carries a `citations` list; each entry has the document index, the
    # position and `cited_text`, the exact passage. `cited_text` is extracted by the
    # API, not written by the model: it does not count as output tokens (switching
    # citations on adds a little to the input tokens instead). When streaming,
    # citations arrive as `citations_delta` events (lesson 2.3).
    content, first_usage = claude_or_recorded(messages, recorded["cited"], send)
    text_blocks = [block for block in content if block.get("type") == "text"]
    show.data(shorten(text_blocks[:2]), "first two text blocks of the reply, as returned")
    # The footnote view is what a product would show: the answer with [n] markers
    # and the quoted source behind each marker. A product runs the checker BEFORE
    # showing anything; the lesson prints both so you can see what was checked.
    print_with_footnotes(content)
    verdict = verify_reply(content, documents)
    report(verdict, expected="grounded")
    log.append(grounding_record("3-cited", question, "citations", doc_ids, content, verdict))
    # To continue the conversation, send this reply back as the assistant message
    # UNCHANGED. Do not copy its cited blocks into a user message: on API version
    # 2026-10-21 a user-side text block with a non-empty citations list is rejected.

    # ------------------------------------------------------------------ 4 --
    show.step("4. Not found, and a reply that must be rejected")
    # THERE IS NO "NOT FOUND" FIELD. The citations documentation describes no signal
    # for a question the documents cannot answer. Whether the model admits the gap is
    # decided by the prompt, so the checker runs on every reply, live or not.
    rental = "Do you rent out bicycles, and what does a day cost?"
    rental_messages = [{"role": "user", "content": blocks + [{"type": "text", "text": rental}]}]
    show.value("question", rental)
    content, second_usage = claude_or_recorded(rental_messages, recorded["not_found"], send)
    print_with_footnotes(content)
    verdict = verify_reply(content, documents)
    report(verdict, expected="not_found")
    log.append(grounding_record("4-not-found", rental, "citations", doc_ids, content, verdict))
    if first_usage is not None and second_usage is not None:
        # Both requests share the prefix (system prompt + documents) up to the
        # breakpoint. The first should WRITE the cache, the second should READ it.
        written = first_usage.get("cache_creation_input_tokens") or 0
        read = second_usage.get("cache_read_input_tokens") or 0
        show.value("request 1 cache write", f"{written} tokens")
        show.value("request 2 cache read", f"{read} tokens")
        if not written and not read:
            show.note("Nothing was cached. Usual causes: the prefix is shorter than the model's "
                      "minimum cacheable length, or the two requests were over 5 minutes apart.")

    print()
    show.say("Now a reply that looks fine and is not. (Always a recorded example: a model cannot be asked to fail on cue.)")
    print_with_footnotes(recorded["bad"])
    verdict = verify_reply(recorded["bad"], documents)
    report(verdict, expected="rejected")
    log.append(grounding_record("4-bad", "(recorded example)", "citations", doc_ids, recorded["bad"], verdict))
    show.say(f"""
        The first sentence has no citation, and it is wrong: the price list says 95
        euros. The second has a citation whose position does not hold the quoted
        text, which is what you see when your copy of a document was edited after
        the reply was stored. A rejected reply is not shown. The application answers
        "{NOT_FOUND}" or hands over to a person.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Other models: quotes first, then the answer")
    # Your local model has no citations feature, so here the PROMPT asks for the
    # evidence and the CODE checks it. Quotes first, answer second is also Anthropic's
    # advice for reducing invented answers over long documents. Compared with this
    # prompt-only approach, the API feature guarantees valid pointers and, in
    # Anthropic's own evaluations, cites the most relevant passages more often.
    # This step runs for real on every back end.
    asked = [
        (question, "grounded"),
        ("Can I get my money back for a helmet I bought last week?", "grounded"),
        (rental, "not_found"),
    ]
    scripted = [
        '<quote doc="warranty">Every new bicycle sold by Spoke & Sprocket carries a frame warranty '
        "of five years from the date of purchase.</quote>\n"
        '<quote doc="warranty">The frame warranty is void if the frame has been repainted, drilled '
        "or welded.</quote>\n"
        "<answer>The frame is covered for five years from purchase. The warranty is void if the "
        "frame has been repainted, drilled or welded.</answer>",
        '<quote doc="returns">Unused accessories and clothing can be returned within 30 days of '
        "purchase for a full refund.</quote>\n"
        "<answer>Yes, if the helmet is unused: accessories can be returned within 30 days for a "
        "full refund.</answer>",
        SENTINEL,
    ]
    tally = {"as expected": 0, "quotes": 0, "verbatim": 0}
    for number, ((asked_question, expected), offline_reply) in enumerate(zip(asked, scripted), 1):
        reply = chat(
            [{"role": "user", "content": tagged_sources(documents, asked_question)}],
            system=FALLBACK_RULES,
            max_tokens=800,
            # temperature=0 makes a local model as repeatable as it can be. It is
            # NOT sent to Claude: current Claude models reject sampling parameters.
            temperature=0,
            offline=offline_reply,
            provider=fallback,
        )
        show.value("question", asked_question)
        show.reply(reply)
        verdict = check_quotes(reply.text, documents)
        report(verdict, expected)
        log.append(grounding_record(f"5-quotes-{number}", asked_question, "quotes", doc_ids,
                                    reply.text, verdict))
        if verdict["status"] == expected:
            tally["as expected"] += 1
        tally["quotes"] += verdict["quotes"]
        tally["verbatim"] += verdict["verbatim"]
        print()
    show.value("verdicts as expected", f"{tally['as expected']} of {len(asked)}")
    show.value("quotes word for word", f"{tally['verbatim']} of {tally['quotes']}")
    if (fallback or current_provider()) != "offline":
        show.note("A real model answered, so these counts depend on the model (compare with "
                  "--offline). Typical slips: a quote that was tidied up, so it is no longer word "
                  "for word, and an answer to the rental question, which no document covers.")
        show.note("A rejected reply may still state the right answer. Its evidence does not "
                  "check out, so a strict product does not show it.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. One cited value per field (citations cannot be combined with JSON outputs)")
    # Structured outputs (lesson 3.6) force the whole reply to be one JSON value.
    # Citations need the reply split into text blocks. The two cannot be combined:
    # a request with citations enabled AND `output_config.format` gets a 400 error.
    # A prompt that says "return only JSON" is accepted but may come back with few
    # or no citations. The documented pattern is one line per field, parsed here.
    wanted = ["frame_warranty_years", "accessory_return_days", "full_service_price_euros", "rental_price_per_day"]
    field_prompt = (
        f"Extract these fields from the documents: {', '.join(wanted)}.\n"
        'Answer with one line per field in the form "field: value", and cite the document '
        "for each line. After the colon, write only the value, with no explanation or "
        'quotation. If the documents do not state a field, write "not stated" as its value.'
    )
    show.block({"type": "text", "text": field_prompt})
    field_messages = [{"role": "user", "content": blocks + [{"type": "text", "text": field_prompt}]}]
    content, _ = claude_or_recorded(field_messages, recorded["fields"], send)
    fields = parse_field_lines(content, wanted)
    rows = []
    for name in wanted:
        field = fields.get(name, {"value": "", "citations": []})
        # The API does not promise a value or a citation for every field, so check.
        usable = bool(field["value"]) and bool(field["citations"])
        rows.append([name, field["value"] or "(missing)", len(field["citations"]),
                     "use" if usable else "do not use: no citation"])
    show.table(rows, ["field", "value", "citations", "decision"])

    # ------------------------------------------------------------------ 7 --
    show.step("7. Retrieval: a hit, a miss, and search_result blocks")
    chunks = make_chunks(documents)
    show.value("chunks (paragraphs)", len(chunks))
    hit_question = "When is the frame warranty void?"
    hits = retrieve(hit_question, chunks)
    show.value("question", hit_question)
    show.table([[chunk["source"], score, chunk["text"][:44] + "..."] for score, chunk in hits],
               ["retrieved chunk", "matching words", "text"])
    # ASSEMBLY is the third place retrieval can fail: the chunks must reach the
    # model in the shape the prompt expects, or it answers from memory. On Claude
    # the shape is a `search_result` block: `source` (any stable id or URL), `title`
    # and `content` (text blocks) are required. Citations are OFF by default here
    # and, as with documents, every search result in a request must use the same
    # setting. The blocks go in a user message, as below, or inside the tool_result
    # of your own search tool (that tool_result may then hold only search results).
    # Chunking, matching and assembly are three of the stages lesson 10.7 tests one
    # by one when it traces a wrong answer back to where it started.
    results = [{"type": "search_result", "source": chunk["source"], "title": chunk["title"],
                "content": [{"type": "text", "text": chunk["text"]}],
                "citations": {"enabled": True}} for _, chunk in hits]
    search_messages = [{"role": "user", "content": results + [{"type": "text", "text": hit_question}]}]
    show.data(shorten(search_messages), "messages with search_result blocks")
    # The citation type is `search_result_location`. It names your `source` and
    # `title`, so a product can link straight to the article. Claude cites whole
    # content blocks: for finer citations, split a chunk into several text blocks.
    content, _ = claude_or_recorded(search_messages, recorded["search_result"], send)
    print_with_footnotes(content)
    verdict = verify_reply(content, search_results=results)
    report(verdict, expected="grounded")
    log.append(grounding_record("7-hit", hit_question, "citations", [chunk["id"] for _, chunk in hits],
                                content, verdict))

    # THE MISS. The returns policy answers this question ("Unused accessories ...
    # can be returned ... for a full refund"), and step 5 answered it from the whole
    # documents. The customer's words are "money back" and "helmet". None of them
    # is in that paragraph, so the retriever never returns it.
    miss_question = asked[1][0]
    misses = retrieve(miss_question, chunks)
    print()
    show.value("question", miss_question)
    show.table([[chunk["source"], score, chunk["text"][:44] + "..."] for score, chunk in misses] or [["(nothing)", 0, ""]],
               ["retrieved chunk", "matching words", "text"])
    # If the retriever returned nothing at all, a product would answer not-found
    # without calling the model; here one weak match comes back, so we call it.
    if misses:
        miss_sources = [chunk for _, chunk in misses]
        reply = chat([{"role": "user", "content": tagged_sources(miss_sources, miss_question)}],
                     system=FALLBACK_RULES, max_tokens=800, temperature=0, offline=SENTINEL,
                     provider=fallback)
        show.reply(reply)
        verdict = check_quotes(reply.text, miss_sources)
        report(verdict, expected="not_found")
        log.append(grounding_record("7-miss", miss_question, "quotes", [c["id"] for c in miss_sources],
                                    reply.text, verdict))
    show.say("""
        The right outcome here is NOT_FOUND: the model was given the wrong paragraph
        and must not invent a refund rule from it. That is the trade. Full context
        answered this question; retrieval lost it. The not-found path turns the
        retrieval miss into "ask a person" instead of into a wrong answer.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Full context or retrieval: decide with numbers")
    # FULL CONTEXT is the simple design: nothing to build, nothing to miss, and the
    # prefix can be cached. It is bounded twice. By the window: input larger than
    # the model's context window is refused with a 400 error. And by quality before
    # that: accuracy and recall fall as the token count grows ("context rot",
    # lesson 3.1), so "it fits" is necessary, not sufficient. Measure before you
    # fill a window. RETRIEVAL is needed when the corpus does not fit, or changes
    # so often that a cache never stays warm. It adds the three failure points of
    # step 7 and a system to keep running.
    # FRESHNESS cuts both ways. Full context is always current if you read the
    # documents at request time; an edit only costs you one cache write. A retrieval
    # index is a COPY: it must be updated as often as the corpus changes, or it
    # returns chunks of a policy that no longer exists.
    profile_file = json.loads((DATA / "07_corpus_profiles.json").read_text(encoding="utf-8"))
    # Price the model the claude back end would use; if pricing.py has no entry
    # for it, fall back to the lab's default model.
    model = claude_model() if claude_model() in pricing.MODELS else "claude-opus-5-5"
    price = pricing.MODELS[model]
    show.value("prices for", f"{model}, list prices recorded {pricing.PRICE_SNAPSHOT}")
    show.value("input / cache read", f"${price.input:.2f} / ${price.cache_read:.2f} per million tokens")
    rows, reasons = [], []
    for profile in profile_file["profiles"]:
        if profile["corpus_tokens"] is None:      # the first profile is this lesson's files
            profile["corpus_tokens"] = sum(estimate_tokens(d["text"]) for d in documents)
        result = context_strategy(profile, price)
        if not result["fits"]:                    # it cannot be sent whole at any price
            full, cached = "n/a", "n/a"
        else:
            full = f"${result['full']:.4f}"
            cached = f"${result['cached']:.4f}" if result["cached"] is not None else "cold"
        rows.append([profile["name"], f"{profile['corpus_tokens']:,}", "yes" if result["fits"] else "NO",
                     full, cached, f"${result['retrieval']:.4f}", result["choice"]])
        reasons.append(f"{profile['name']}: {result['reason']}")
    show.table(rows, ["corpus", "tokens", "fits", "full", "cached", "retrieve", "choice"])
    print()
    for reason in reasons:
        show.note(reason)
    show.say("""
        Dollar columns are input cost per query, worked out from the example rates
        in data/07_corpus_profiles.json. They are arithmetic on recorded list prices,
        not measurements: check the pricing page before quoting them. On Claude
        Haiku 5.5 prompts over 100,000 tokens are billed at a higher rate, which
        this calculator does not model.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. A grounding record for every answer")
    # Steps 3, 4, 5 and 7 checked each answer and printed a verdict. Printed once, a
    # verdict is gone. Written down as ONE JSON LINE PER ANSWER, it becomes a number
    # you can watch. A rising not-found rate can mean a gap in the documents, a worse
    # retriever, or customers asking about something new. A rising rejected rate can
    # mean that the model, the prompt or a document changed. To tell which, a real
    # record also carries the time, the model, the prompt version and the id of the
    # request's trace (lesson 11.1). They are left out here to keep the output fixed.
    OUT.mkdir(parents=True, exist_ok=True)
    log_file = OUT / "grounding_log.jsonl"
    log_file.write_text("".join(json.dumps(record) + "\n" for record in log), encoding="utf-8")
    show.value("records written", f"{len(log)} lines to {log_file.relative_to(ROOT).as_posix()}")
    show.data(shorten(log[0], 60), "the first record (long text shortened for display)")
    show.table([[r["answer_id"], r["path"], len(r["sent"]), ", ".join(r["cited"]) or "-", r["status"]]
                for r in log], ["answer", "path", "sources sent", "cited", "verdict"])

    # THE RATES. Two denominators, on purpose. The grounded and rejected rates count
    # only replies that tried to answer: a not-found reply is neither a success nor a
    # failure of grounding. The not-found rate counts every reply. "Grounded" means
    # what the checkers prove: the cited text exists. Not that the answer is right.
    grounded, not_found, rejected = (sum(r["status"] == status for r in log)
                                     for status in ("grounded", "not_found", "rejected"))
    attempted = grounded + rejected               # never 0: step 4's bad reply is always logged
    show.value("grounded-answer rate", f"{grounded} of {attempted} answers = {grounded / attempted:.0%}")
    show.value("rejected rate", f"{rejected} of {attempted} answers = {rejected / attempted:.0%}")
    show.value("not-found rate", f"{not_found} of {len(log)} replies = {not_found / len(log):.0%}")
    show.value("cited but not sent", f"{sum(bool(r['cited_not_sent']) for r in log)} replies")
    show.note("These rates show the arithmetic, not how often a model fails: recorded and scripted "
              "replies are counted too, and 4-bad was made to fail. Count your own over real traffic.")

    # A NOT-FOUND IS NOT ALWAYS A GAP IN THE DOCUMENTS. If the same question got a
    # grounded answer elsewhere in the log, compare the ids: was the source that answer
    # cites also sent this time? No: suspect retrieval. Yes: suspect the model or the
    # prompt. It is a lead, not a proof (see "grounded" above), so read both replies.
    # Customers seldom repeat a question word for word, so lesson 13.3 does this
    # properly, with questions whose right passages a person has labelled.
    for miss in (r for r in log if r["status"] == "not_found"):
        proofs = [r["cited"] for r in log if r["status"] == "grounded" and r["question"] == miss["question"]]
        if not proofs:
            lead = "no grounded answer to this question in the log."
        elif any(set(cited) <= set(miss["sent"]) for cited in proofs):
            lead = "answered elsewhere from sources that were sent here too: suspect the model or the prompt."
        else:
            lead = f"answered elsewhere from '{', '.join(proofs[0])}', not sent in full here: suspect retrieval."
        show.note(f"{miss['answer_id']}: {lead}")

    # WHEN THE TEXT MAY NOT BE STORED (a customer agreement, personal data in the
    # question), drop the question, the answer and any quoted passage. Keep the ids,
    # the verdict and the counts.
    print()
    show.data(metadata_only(log[-1]), "the last record, metadata only")
    show.say("""
        Every rate above can be computed from the metadata-only record, and the
        question hash still finds repeated questions. What you lose is the ability to
        read why one answer failed; keep the text, if at all, in a separate store with
        a short retention.
    """)
    show.note("Next: lesson 10.7 traces one wrong answer to its stage, 11.2 sets what a log may "
              "keep, and 13.3 measures retrieval and groundedness on labelled questions.")

    show.takeaways([
        "A grounding instruction has three parts: only these documents, explicit permission "
        "to say they are silent, and the exact not-found sentence code can recognise.",
        "Citations are data. Verify them in code (the cited text must equal the source at "
        "that position), flag uncited claims, and do not show a reply that fails.",
        "Citations and JSON outputs cannot share a request. Ask for one line per field and "
        "parse the lines; check that every field has a value and a citation.",
        "Small, stable corpus: send whole documents, cached, with the breakpoint after the "
        "documents and before the question. Too large or always changing: retrieve.",
        "Retrieval adds three places to fail: chunking, matching and assembly. The "
        "not-found path keeps a retrieval miss from becoming an invented answer.",
        "Decide with numbers: corpus tokens, queries per day, changes per day and price. "
        "Log one grounding record per answer and watch the not-found and rejected rates.",
    ])

    # TRY THIS
    # --------
    # 1. Change one word in the first sentence of data/07_policy_warranty.txt and run
    #    with --offline. The recorded citations in step 3 no longer match the text
    #    at their positions and the reply is rejected. The step 5 quote of that
    #    sentence fails too, so step 9's grounded-answer rate falls from 80% to
    #    40% (try "carries" -> "gives"). Undo the change afterwards.
    # 2. In step 7 ask "What voids the frame warranty?" instead. "voids" is not the
    #    word "void" (word matching is literal), so the right chunk only ties with
    #    the first paragraph and drops to second place. The recorded reply then
    #    fails to verify, as it cites result 0.
    # 3. In data/07_corpus_profiles.json set the handbook to 600000 tokens. It still
    #    fits the window, but the choice flips to retrieval on cost. Then change
    #    COST_TOLERANCE and see that this line is your decision, not the API's.
    # 4. Delete the last line of FALLBACK_RULES ("Form 2 is a correct and expected
    #    reply. Never guess.") and run on your local model a few times. Watch what
    #    happens to the rental question.


if __name__ == "__main__":
    run_lesson(main)
