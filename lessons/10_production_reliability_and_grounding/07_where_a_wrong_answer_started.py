"""
Lesson 10.7: Where a wrong answer started - stage-by-stage diagnosis, citations and stated uncertainty

WHAT YOU WILL LEARN
-------------------
* The seven places where an answer built on retrieved text can go wrong,
  from the corpus to the citation, and the one test that settles each.
* How to give every reported wrong answer to the FIRST stage that failed,
  and why the fix belongs at that stage and nowhere else.
* How to treat citations as a contract that code checks: every claim maps to
  a quoted span that exists in a passage that was really sent.
* How to turn retrieval score, citation coverage and agreement between samples
  into an answer, hedge, escalate or "I could not find it" decision.
* How Claude's citations feature, search result blocks and the web search
  tool carry these ideas, and how to audit cited URLs against an allowlist.

WHY IT MATTERS
--------------
When an assistant that answers from documents gets something wrong, the first
reaction is "the model made it up, tighten the prompt". Most of the time that
is the wrong stage: the fact was never written down, the indexer cut the
sentence in half, or the passage was ranked fourth when three were sent. A
prompt cannot repair text the model never saw. Finding the stage takes minutes
if the right things were logged, and it tells you who owns the fix.

HOW TO RUN
----------
    python run.py 10.7                    steps 1-7 are code on recorded data; step 8 asks your local model
    python run.py 10.7 --offline          scripted replies, the same output every run
    python run.py 10.7 --provider claude  step 8 asks before sending 12 small requests to Claude

WORDS USED
----------
corpus            All the documents the assistant may answer from.
chunk             A piece of a document: the unit that is indexed, retrieved and cited.
evidence          The sentence of the corpus that answers a question. A person labels it.
candidate         A chunk the matcher scored above zero for a question.
top_k             How many of the best candidates are passed on to the prompt.
assembly          Building the prompt from the chosen chunks, inside a size budget.
claim             One sentence of an answer that states a fact.
contract          A rule code can check: here, every claim carries a quote from a sent passage.
coverage          The share of an answer's claims that pass the contract.
agreement         Of several answers to the same question, the share that say the same.
hedge / escalate  Show the answer with a request to confirm it / hand it to a person.
allowlist         The list of web domains a search may use (allowed_domains).
"""

import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_model, claude_request, current_provider, estimate_tokens, pricing, run_lesson, show  # noqa: E402

# SOURCES: the product facts in this lesson were read from these pages.
# https://platform.claude.com/docs/en/build-with-claude/citations
# https://platform.claude.com/docs/en/build-with-claude/search-results
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools   (domain filtering)
# https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-hallucinations

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_10_7"     # files this lesson writes at run time


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def squeeze(text):
    """Collapse line breaks and runs of spaces, so a sentence matches however it was wrapped."""
    return " ".join(text.split())


# --- The retrieval pipeline, small enough to read in one sitting ---------------
# Lesson 10.6 builds and tunes a retriever. This one is deliberately plain, so
# that every stage can be inspected and tested on its own.

STOPWORDS = set("a an and are as at be been by can do does for from get has have how i if in is it its me my "
                "need not of on or out that the this to was we what when which while with you your".split())
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# The pipeline as it ran in production during the week of the reports.
DEPLOYED = {
    "chunker": "windows", "chunk_words": 40,    # cut every 40 words, wherever that falls
    "expand": False,             # use the customer's words as they are
    "scorer": "count",           # score = how often the question's words occur in the chunk
    "top_k": 3,                  # pass the best 3 candidates to the prompt
    "budget": 350,               # context budget. The author meant TOKENS ...
    "budget_unit": "characters", # ... but the code compares it with len(text)
}

# A tiny stand-in for query rewriting or matching by meaning (lesson 10.6): the
# words customers use, mapped to the words the documents use.
EXPANSIONS = {"money": ["refund"], "jersey": ["clothing"], "worn": ["unused"]}

# Candidate fixes: (name, the stage it is aimed at, the ONE setting it changes).
# The first changes nothing in the pipeline: it is the reflex, a better prompt.
FIXES = [
    ("rewrite the system prompt", "generation", {}),
    ("sentence-aware chunks", "chunking", {"chunker": "sentences"}),
    ("expand the query", "matching", {"expand": True}),
    ("weigh rare words higher", "ranking", {"scorer": "rarity"}),
    ("raise top_k from 3 to 6", "ranking", {"top_k": 6}),
    ("count the budget in tokens", "assembly", {"budget_unit": "tokens"}),
]
REPAIRED = dict(DEPLOYED, chunker="sentences", expand=True, scorer="rarity", budget_unit="tokens")


def content_words(text):
    """Lowercase words without stopwords, with a crude plural rule (bolts -> bolt)."""
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


def build_chunks(documents, config):
    """CHUNKING. "windows" cuts every N words, ignoring sentences and paragraphs.
    "sentences" packs whole sentences up to N words and never crosses a paragraph."""
    size, chunks = config["chunk_words"], []
    for document in documents:
        if config["chunker"] == "windows":
            words = document["text"].split()
            texts = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
        else:
            texts = []
            for paragraph in document["text"].split("\n\n"):
                current = []
                for sentence in SENTENCE_END.split(squeeze(paragraph)):
                    if current and len(" ".join(current + [sentence]).split()) > size:
                        texts.append(" ".join(current))
                        current = []
                    current.append(sentence)
                texts.append(" ".join(current))
        chunks += [{"id": f"{document['id']}#{n}", "title": document["title"], "text": text}
                   for n, text in enumerate(texts, 1)]
    return chunks


def run_pipeline(question, documents, config):
    """Run chunking, matching, ranking and assembly for one question and keep every
    intermediate result. In production the same record comes from your logs."""
    chunks = build_chunks(documents, config)
    bags = [content_words(chunk["text"]) for chunk in chunks]

    # MATCHING. The question's content words, plus their expansions when on.
    asked = list(dict.fromkeys(content_words(question)))
    words = asked + [e for w in asked for e in EXPANSIONS.get(w, [])] if config["expand"] else asked
    # A word found in few chunks tells chunks apart better than a word found in
    # many: weight = log(1 + chunks / chunks that contain the word).
    weight = {w: math.log(1 + len(chunks) / max(1, sum(w in bag for bag in bags))) for w in words}
    ranked = []
    for chunk, bag in zip(chunks, bags):
        if config["scorer"] == "count":
            score = sum(bag.count(w) for w in words)
        else:
            score = sum(weight[w] for w in words if w in bag)
        if score > 0:                       # a candidate: it shares a word with the question
            ranked.append((score, chunk))
    # RANKING. Best first. Python's sort is stable, so ties keep document order.
    ranked.sort(key=lambda pair: -pair[0])
    top = ranked[:config["top_k"]]

    # ASSEMBLY. Add "[id] text" blocks in rank order until the budget is used up.
    # The last block is cut where the budget ends: a hard cut, mid-sentence.
    limit = config["budget"] * (4 if config["budget_unit"] == "tokens" else 1)   # about 4 characters per token
    passages, used = {}, 0
    for _, chunk in top:
        room = limit - used - len(f"[{chunk['id']}] ")
        if room <= 0:
            break
        passages[chunk["id"]] = chunk["text"][:room]
        used += len(f"[{chunk['id']}] ") + len(passages[chunk["id"]]) + 1
    context = "\n".join(f"[{chunk_id}] {text}" for chunk_id, text in passages.items())

    # RETRIEVAL SCORE for the uncertainty decision (step 7): the share of the
    # question's weighted words that the best chunk covers, from 0 to 1. A word
    # counts as covered when the chunk holds it or one of its expansions.
    share = 0.0
    if ranked:
        best = set(content_words(ranked[0][1]["text"]))
        covered = [w for w in asked if w in best or (config["expand"] and best & set(EXPANSIONS.get(w, [])))]
        share = sum(weight[w] for w in covered) / sum(weight[w] for w in asked)
    return {"chunks": chunks, "ranked": ranked, "top": top, "passages": passages,
            "context": context, "share": share}


# --- The reply format, its parser and the citation contract (steps 4, 6 and 8) ---

SENTINEL = "NOT_FOUND"
NOT_FOUND_TEXT = "I could not find that in the workshop documents. I can pass your question to the service desk."
MIN_QUOTE_WORDS = 4
ANSWER_RULES = (
    "You answer questions for the Spoke & Sprocket bicycle workshop.\n"
    "Use only the passages in the user message. Do not use anything else you know.\n\n"
    "Reply with one or more pairs of lines in exactly this form:\n"
    "CLAIM: one sentence of the answer\n"
    "QUOTE [passage id]: words copied exactly from that passage that support the claim\n\n"
    f"If the passages do not contain the answer, reply with the single word {SENTINEL}.\n"
    f"{SENTINEL} is a correct and expected reply. Never guess, and never complete a sentence that is cut off."
)
CLAIM_LINE = re.compile(r"^[\s*\-]*CLAIM[\s*]*:\s*(.+)$", re.IGNORECASE)
QUOTE_LINE = re.compile(r"^[\s*\-]*QUOTE[\s*]*\[?\s*([\w#.\-]+)\s*\]?[\s*]*:\s*(.+)$", re.IGNORECASE)


def numbers(text):
    return re.findall(r"\d+(?:\.\d+)?", text)


def parse_reply(text):
    """Turn a reply into {"not_found": bool, "claims": [{"text", "source", "quote"}]}.
    Defensive on purpose: a model may ignore the format. Text with no CLAIM line
    becomes ONE claim with no quote, which the contract rejects. Nothing raises."""
    claims = []
    for line in text.splitlines():
        claim, quote = CLAIM_LINE.match(line), QUOTE_LINE.match(line)
        if claim:
            claims.append({"text": claim.group(1).replace("**", "").strip(), "source": None, "quote": None})
        elif quote and claims and claims[-1]["quote"] is None:      # models like to decorate: "...", *...*
            claims[-1].update(source=quote.group(1), quote=squeeze(quote.group(2)).strip("\"'*_ \u201c\u201d"))
    if not claims and SENTINEL in text:
        return {"not_found": True, "claims": []}
    if not claims and text.strip():
        claims = [{"text": squeeze(text), "source": None, "quote": None}]
    return {"not_found": False, "claims": claims}


def check_contract(reply, passages):
    """THE CITATION CONTRACT, one verdict per claim. `passages` maps passage id
    to the text AS SENT in that request (after any cut by the assembler).
      1. the claim has a quote          2. the quote names a passage that was sent
      3. the quote has 4 words or more  4. it is in that passage word for word
      5. every number in the claim is also in the quote
    Rule 5 is a cheap stand-in for "the quote supports the claim". It catches a
    changed price or torque value. It does not prove that a claim follows from
    its quote: that needs labelled cases or a grader model (lesson 13.3)."""
    statuses = []
    for claim in reply["claims"]:
        quote, source = claim["quote"], claim["source"]
        if not quote:
            status = "no quote"
        elif source not in passages:
            status = f"names {source}, which was not sent"
        elif len(quote.split()) < MIN_QUOTE_WORDS:
            status = "quote too short to support anything"
        elif quote not in squeeze(passages[source]):
            elsewhere = [pid for pid, text in passages.items() if quote in squeeze(text)]
            status = (f"quote is in {elsewhere[0]}, not in {source}" if elsewhere
                      else "quote is in no passage that was sent")
        elif not set(numbers(claim["text"])) <= set(numbers(quote)):
            status = "claim states a number its quote does not"
        else:
            status = "ok"
        statuses.append(status)
    supported = statuses.count("ok")
    return {"statuses": statuses, "claims": len(statuses), "supported": supported,
            "coverage": supported / len(statuses) if statuses else 0.0}


# --- Stage attribution (steps 3 to 5) ------------------------------------------

# One row per stage: the test that settles it, who owns a failure, the kind of fix.
STAGE_GUIDE = [
    ("corpus", "the evidence is in some document", "content owner", "write the document; say 'not found' until then"),
    ("chunking", "ONE chunk holds the whole evidence", "indexing", "split on structure, add overlap (10.6)"),
    ("matching", "that chunk scores above 0 for the question", "retrieval", "query rewriting, hybrid search (10.6)"),
    ("ranking", "its rank is within top_k", "retrieval", "better scoring, or a reranker over a wider set (10.6)"),
    ("assembly", "the evidence is in the context as sent", "application", "right budget unit; never cut a chunk"),
    ("generation", "the answer states the labelled value", "prompt and model", "grounding rules, quotes first (3.7)"),
    ("citation", "every claim passes the contract (step 6)", "application", "check before showing; reject or repair"),
]
STAGES = [row[0] for row in STAGE_GUIDE]


def diagnose(case, documents, run, config, retrieval_only=False):
    """Run the stage tests in pipeline order and stop at the FIRST failure. A
    stage can only be judged if its input was sound: there is no point asking
    whether the model used a passage it never received. Returns (failed stage
    or None, {stage: "ok" | "FAIL"}, one line of detail). retrieval_only=True
    stops after assembly (step 5: recorded replies belong to the old pipeline)."""
    evidence, results = case["evidence"], {}

    def failed(stage, detail):
        results[stage] = "FAIL"
        return stage, results, detail

    # 1. CORPUS: is the fact written down anywhere?
    if not evidence or not any(evidence in squeeze(d["text"]) for d in documents):
        return failed("corpus", "no document states this")
    results["corpus"] = "ok"
    # 2. CHUNKING: does one chunk hold the whole evidence sentence?
    gold = [chunk["id"] for chunk in run["chunks"] if evidence in chunk["text"]]
    if not gold:
        pair = next((f"{a['id']} and {b['id']}" for a, b in zip(run["chunks"], run["chunks"][1:])
                     if evidence in a["text"] + " " + b["text"]), "two chunks")
        return failed("chunking", f"the sentence is split between {pair}")
    results["chunking"] = "ok"
    # 3. MATCHING: did the question reach that chunk at all (score above zero)?
    order = [chunk["id"] for _, chunk in run["ranked"]]
    ranks = [order.index(chunk_id) + 1 for chunk_id in gold if chunk_id in order]
    if not ranks:
        return failed("matching", f"{gold[0]} shares no word with the question")
    results["matching"] = "ok"
    # 4. RANKING: is it inside the top_k that go on to the prompt?
    if min(ranks) > config["top_k"]:
        return failed("ranking", f"{gold[0]} is rank {min(ranks)}, top_k is {config['top_k']}")
    results["ranking"] = "ok"
    # 5. ASSEMBLY: is the evidence in the context string that was sent?
    if evidence not in squeeze(run["context"]):
        return failed("assembly", f"{gold[0]} is rank {min(ranks)}, but the budget cut it "
                                  f"({len(run['context'])} characters sent)")
    results["assembly"] = "ok"
    if retrieval_only:
        return None, results, f"reaches the prompt at rank {min(ranks)}"
    # 6. GENERATION: the evidence was in the prompt. Does the answer state the value?
    reply = parse_reply(case["recorded_reply"])
    contract = check_contract(reply, run["passages"])
    said = " ".join(claim["text"] for claim in reply["claims"])
    if reply["not_found"]:
        return failed("generation", "said NOT_FOUND although the passage was in the prompt")
    if not all(key in said for key in case["answer_keys"]):
        contradicted = any(status.startswith("claim states") for status in contract["statuses"])
        return failed("generation", "contradicts the passage it quotes" if contradicted
                      else "ignores the passage: nothing is quoted from it")
    results["generation"] = "ok"
    # 7. CITATION: the answer is right. Does every claim pass the contract?
    if contract["coverage"] < 1:
        return failed("citation", next(s for s in contract["statuses"] if s != "ok"))
    results["citation"] = "ok"
    return None, results, "nothing failed"


# --- Stated uncertainty: a labelled history, bins and expected cost (steps 7, 8) ---

# What each outcome costs the workshop, in euros. These are the OWNER'S
# estimates, written down so they can be argued about. They are not statistics.
COSTS = {
    # an ordinary question: prices, opening hours, returns
    False: {"wrong": 40.0, "wrong_hedged": 10.0, "hedge_friction": 1.0, "handoff": 4.0},
    # a safety value (torque, brakes): a warning does not make a wrong value safe
    True: {"wrong": 400.0, "wrong_hedged": 400.0, "hedge_friction": 1.0, "handoff": 4.0},
}
BIN_EDGES = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RETRIEVAL_FLOOR = 0.34      # below this nothing worth sending was found. A starting value:
                            # set yours from the scores of questions you know are answerable.


def simulate_history(rng, count=1500):
    """A SIMULATED labelled history: past answers with their signals and a reviewer's
    verdict. A seeded generator stands in for graded production samples (lesson 13.5)."""
    rows = []
    for _ in range(count):
        quality = rng.random() ** 0.3                  # hidden from the system: most answers are good
        retrieval = min(1.0, max(0.0, quality + rng.gauss(0, 0.06)))
        coverage = 1.0 if rng.random() < 0.6 + 0.4 * quality else rng.choice([0.5, 0.5, 0.0])
        agreement = (1 + sum(rng.random() < 0.75 + 0.25 * quality for _ in range(2))) / 3   # 1/3, 2/3 or 3/3
        correct = rng.random() > 1.2 * (1 - quality) ** 2
        rows.append({"confidence": min(retrieval, coverage, agreement), "correct": correct})
    return rows


def calibrate(history):
    """Measured error rate per confidence bin. Confidence is the WEAKEST of the three
    signals. `p_upper` is the upper end of a 95% interval for the rate (Wilson
    score interval): 2 wrong in 392 measures 0.5%, but the truth may be 1.8%."""
    bins, z = [], 1.96
    for low, high in zip(BIN_EDGES, BIN_EDGES[1:]):
        rows = [r for r in history if low <= r["confidence"] < high or (high == 1.0 and r["confidence"] == 1.0)]
        n, wrong = max(1, len(rows)), sum(1 for r in rows if not r["correct"])
        p = wrong / n
        upper = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
        bins.append({"low": low, "high": high, "count": len(rows), "wrong": wrong, "p_wrong": p, "p_upper": upper})
    return bins


def action_costs(p_wrong, costs):
    """Expected cost in euros of each action for an answer that is wrong with probability p_wrong."""
    return {"answer": p_wrong * costs["wrong"],
            "hedge": p_wrong * costs["wrong_hedged"] + (1 - p_wrong) * costs["hedge_friction"],
            "escalate": costs["handoff"]}


def decide(confidence, high_stakes, bins):
    """Find the measured error rate for this confidence and take the cheapest
    action. A safety value uses the UPPER end of the interval: when a wrong
    answer is this expensive, a rate measured on few answers is not enough."""
    found = next(b for b in bins if confidence < b["high"] or b["high"] == 1.0)
    p_wrong = found["p_upper"] if high_stakes else found["p_wrong"]
    costs = action_costs(p_wrong, COSTS[high_stakes])
    return min(costs, key=costs.get), p_wrong


def signature(reply):
    """What an answer SAYS, as something two samples can be compared on: the numbers in its
    claims. For answers without numbers, compare a normalised field or use a grader model."""
    if reply["not_found"]:
        return SENTINEL
    return " ".join(sorted(set(numbers(" ".join(claim["text"] for claim in reply["claims"]))))) or "(no number)"


# --- Claude's own citation shapes and the web search audit (steps 9 and 10) ----

def search_result_blocks(run):
    """The retrieved passages as `search_result` content blocks. Claude cites whole
    content blocks, so each sentence gets its own text block."""
    by_id = {chunk["id"]: chunk for chunk in run["chunks"]}
    return [{"type": "search_result",
             "source": f"kb://{chunk_id}",                    # any stable string: a URL or your own id
             "title": by_id[chunk_id]["title"],
             "content": [{"type": "text", "text": s} for s in SENTENCE_END.split(text)],
             "citations": {"enabled": True}}                  # off by default; all results must agree
            for chunk_id, text in run["passages"].items()]


def check_api_citations(content, results):
    """The contract for a reply with `search_result_location` citations: (citations, problems)."""
    problems, count = [], 0
    for block in content:
        if block.get("type") != "text":
            continue
        citations = block.get("citations") or []
        if not citations and numbers(block.get("text", "")):
            problems.append(f"a number with no citation: {block['text'].strip()!r}")
        for citation in citations:
            count += 1
            try:
                result = results[citation["search_result_index"]]
                cited = result["content"][citation["start_block_index"]:citation["end_block_index"]]
            except (KeyError, IndexError, TypeError):
                problems.append("a citation points outside the results that were sent")
                continue
            if result["source"] != citation.get("source"):
                problems.append(f"source {citation.get('source')} is not result {citation['search_result_index']}")
            elif "".join(part["text"] for part in cited) != citation.get("cited_text"):
                problems.append(f"our copy of {result['source']} no longer reads as cited (index out of date?)")
    return count, problems


def domain_list_problems(tool):
    """Check a web search tool entry against the documented rules for domain
    lists. The API answers both lists together, or an invalid domain format,
    with a 400. The last check is different: the documentation warns that
    non-ASCII characters can get past domain filters and says to audit lists
    for them. It does not promise a 400, so this check is the one to rely on."""
    allowed, blocked = tool.get("allowed_domains") or [], tool.get("blocked_domains") or []
    problems = ["allowed_domains and blocked_domains are both set: use one, not both"] if allowed and blocked else []
    for entry in allowed + blocked:
        if "://" in entry:
            problems.append(f"{entry!r}: leave out the scheme (https://)")
        elif "*" in entry.split("/", 1)[0]:
            problems.append(f"{entry!r}: a wildcard is allowed in the path only, not in the domain")
        if not entry.isascii():       # a Cyrillic "a" looks like a Latin one and is another domain
            problems.append(f"{entry!r}: holds a non-ASCII character (a look-alike letter?)")
    return problems


def url_allowed(url, allowed_domains):
    """Does this URL fall under an allowlist entry? As documented: an entry
    covers its subdomains, and an entry with a path matches anything after that
    path. Path wildcards are not handled: an entry holding * never matches here."""
    parts = urlsplit(url)
    host, path = (parts.hostname or "").lower(), parts.path or "/"
    for entry in allowed_domains:
        domain, _, prefix = entry.lower().partition("/")
        if "*" not in entry and (host == domain or host.endswith("." + domain)) and path.startswith("/" + prefix):
            return True
    return False


def audit_web_search(response, tool, policy):
    """Read a response that used web search: which URLs came back, which were
    cited, and whether each cited URL is inside the APPROVED policy."""
    searches, returned, cited, errors = 0, set(), [], []
    for block in response["content"]:
        if block.get("type") == "server_tool_use" and block.get("name") == "web_search":
            searches += 1
        elif block.get("type") == "web_search_tool_result":
            # On success `content` is a list of results. On failure it is ONE
            # error object, and the HTTP status of the whole response is still 200.
            if isinstance(block["content"], dict):
                errors.append(block["content"].get("error_code", "unknown"))
            else:
                returned |= {result["url"] for result in block["content"]}
        elif block.get("type") == "text":
            cited += [c["url"] for c in block.get("citations") or [] if c.get("type") == "web_search_result_location"]
    rows = [[url, "yes" if url in returned else "NO",
             "yes" if url_allowed(url, tool["allowed_domains"]) else "NO",
             "yes" if url_allowed(url, policy["allowed_domains"]) else "NO"] for url in cited]
    return {"searches": searches, "errors": errors, "rows": rows,
            "billed": response.get("usage", {}).get("server_tool_use", {}).get("web_search_requests"),
            "outside_policy": [row[0] for row in rows if row[3] == "NO"]}


def main() -> None:
    show.title("Lesson 10.7: Where a wrong answer started")
    documents = load_json("07_kb_documents.json")["documents"]
    cases = load_json("07_wrong_answers.json")["cases"]
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1 --
    show.step("1. Eight wrong answers, and the reflex fix")
    # One week of reports about the service-desk assistant, which answers from three
    # documents and replies in CLAIM / QUOTE lines. Illustrative data, written here.
    replies = {case["id"]: parse_reply(case["recorded_reply"]) for case in cases}
    show.table([[case["id"], case["asked_by"], case["question"]] for case in cases], ["id", "asked by", "question"])
    print()
    show.table([[case["id"], replies[case["id"]]["claims"][0]["text"] if replies[case["id"]]["claims"] else SENTINEL,
                 case["gold_answer"]] for case in cases], ["id", "the assistant said (first claim)", "the right answer"])
    quoted = sum(1 for reply in replies.values() if any(claim["quote"] for claim in reply["claims"]))
    show.value("replies that carry a quote", f"{quoted} of {len(cases)}")
    show.say("""
        The team's first ticket says "the model invents things: tighten the
        system prompt". Look at the count before agreeing: most of these answers
        came WITH a quote, so on the screen they looked grounded. (W8 has the
        right words; its quote points at the wrong passage.) Whether a prompt
        can fix them depends on where each one started.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The pipeline as deployed, and one test per stage")
    # An answer passes through seven stages, and each has ONE test that settles
    # whether it did its job for a question. The tests need a person's label (the
    # evidence sentence and the right value) and a log of the ranked chunk ids and
    # of the context exactly as sent (lesson 11.1: the trace; 11.2: what to store).
    show.data(DEPLOYED, "retrieval settings in production")
    show.value("documents / chunks", f"{len(documents)} / {len(build_chunks(documents, DEPLOYED))}")
    show.table([[stage, test] for stage, test, _, _ in STAGE_GUIDE], ["stage", "it did its job if"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. One answer followed through the stages")
    # W2 is the dangerous one: 6 Nm on a carbon steerer. Where is its evidence?
    case = cases[1]
    run = run_pipeline(case["question"], documents, DEPLOYED)
    show.value("question", case["question"])
    show.value("evidence (labelled)", case["evidence"])
    show.table([[rank, chunk["id"], score, "yes" if rank <= DEPLOYED["top_k"] else "no",
                 f"{len(run['passages'].get(chunk['id'], ''))} of {len(chunk['text'])}",
                 "yes" if case["evidence"] in chunk["text"] else "no"]
                for rank, (score, chunk) in enumerate(run["ranked"], 1)],
               ["rank", "chunk", "score", "in top_k", "characters sent", "holds the evidence"])
    print()
    show.block({"type": "text", "text": run["context"]})
    stage, _, detail = diagnose(case, documents, run, DEPLOYED)
    show.value("first failed stage", f"{stage}: {detail}")
    show.say("""
        No chunk holds the evidence. The 40-word cutter ended one chunk at "the
        limit is" and began the next with "5 Nm". The model saw a sentence that
        stops before its own answer and quoted the half it could see, word for
        word. Nothing about the prompt is wrong. The table shows a second fault
        in passing: top_k is 3, yet only the first chunk arrived whole.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. All eight, each given to the first stage that failed")
    rows, started, runs, details = [], {}, {}, []
    for case in cases:
        runs[case["id"]] = run_pipeline(case["question"], documents, DEPLOYED)
        stage, results, detail = diagnose(case, documents, runs[case["id"]], DEPLOYED)
        started[case["id"]] = stage
        rows.append([case["id"]] + [results.get(name, "-") for name in STAGES])
        details.append([case["id"], stage, detail])
    show.table(rows, ["id"] + STAGES)
    print()
    show.table(details, ["id", "started at", "what the test found"])
    tally = Counter(started.values())
    never_seen = sum(tally[name] for name in STAGES[:5])
    show.value("evidence never in prompt", f"{never_seen} of {len(cases)}")
    show.say(f"""
        A dash means "not judged": a later stage cannot be blamed for input it
        never received. In {never_seen} of {len(cases)} reports the evidence did not reach the
        model, so no wording of the system prompt could have produced the right
        answer. The prompt is the right place to work for the {tally['generation']} that started
        at generation, and the citation check for the last one.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Fix it where it started: one change at a time")
    # Each fix changes ONE setting. For the retrieval reports (W1 to W5) the first
    # five tests run again. The last column is its cost: context tokens per question.
    retrieval_cases = [case for case in cases if started[case["id"]] in STAGES[:5]]
    rows = []
    for name, aimed_at, change in [("(as deployed)", "", {})] + FIXES + [("all four repairs together", "", REPAIRED)]:
        config = dict(DEPLOYED, **change)
        outcome, tokens = [], 0
        for case in cases:
            fixed_run = run_pipeline(case["question"], documents, config)
            tokens += estimate_tokens(fixed_run["context"])
            if case in retrieval_cases:
                stage, _, _ = diagnose(case, documents, fixed_run, config, retrieval_only=True)
                outcome.append(stage or "REACHES")
        rows.append([name, aimed_at] + outcome + [round(tokens / len(cases))])
    show.table(rows, ["fix", "aimed at"] + [case["id"] for case in retrieval_cases] + ["tokens/question"])
    show.say("""
        The prompt rewrite cannot move any of W1 to W5: the evidence never
        reached the model. It is the right tool only for W6 and W7, which this
        table leaves out because it replays the retrieval tests. Each repair
        moves the report that started at its stage, and W1 stays where it is:
        nobody can retrieve a sentence that was never written. Two rows
        deserve a second look.
        Raising top_k moves W4 from "ranking" to "assembly" and fixes nothing,
        because the budget, not top_k, decides what is sent. And sentence-aware
        chunks let W5 through only because shorter chunks happen to fit the
        broken budget: that fault is still there. After every fix, run ALL the
        cases again, not only the one you aimed at.
    """)
    # HOW TO DECIDE IN GENERAL: the stage names the owner and the kind of fix.
    show.table([[stage, owner, fix] for stage, _, owner, fix in STAGE_GUIDE], ["started at", "owner", "kind of fix"])

    # ------------------------------------------------------------------ 6 --
    show.step("6. Citations as a contract that code checks")
    # A quote on the screen proves nothing until it is checked against the
    # passages of THAT request. check_contract() does it claim by claim.
    rows, caught = [], []
    for case in cases:
        reply = replies[case["id"]]
        contract = check_contract(reply, runs[case["id"]]["passages"])
        if reply["not_found"]:
            verdict, problem = "not found", "nothing to check"
        elif contract["coverage"] == 1:
            verdict, problem = "PASSES", "every claim has a real, matching quote"
        else:
            verdict, problem = "rejected", next(s for s in contract["statuses"] if s != "ok")
            caught.append(case["id"])
        rows.append([case["id"], started[case["id"]], contract["claims"], contract["supported"],
                     f"{contract['coverage']:.0%}" if contract["claims"] else "-", verdict, problem])
    show.table(rows, ["id", "started at", "claims", "pass", "coverage", "contract", "first problem"])
    show.value("rejected by the contract", f"{len(caught)} of {len(cases)}  ({', '.join(caught)})")
    passed = [case["id"] for case in cases if case["id"] not in caught]
    show.say(f"""
        The contract stops an invented quote (W1), an unquoted claim (W5, W6), a
        changed number (W7) and a quote filed under the wrong passage (W8). A
        rejected reply is not shown: the customer gets the not-found sentence or
        a person. But {', '.join(passed)} are still wrong, and the contract has no objection.
        W2 and W4 quote a real passage faithfully: half of the right one (W2),
        or a different passage (W4). A valid citation proves a claim can be traced.
        It does not prove the retriever found the right text, so the next step
        adds signals.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Stated uncertainty: three signals and the cost of each outcome")
    # THREE SIGNALS, each between 0 and 1, each cheap to compute per answer:
    #   retrieval score   how much of the question the best chunk covers
    #   citation coverage the share of claims that pass the contract
    #   agreement         of 3 samples of the answer, the share that say the same
    # CONFIDENCE is the weakest of the three. A confidence number means nothing
    # until it is tied to a measured error rate, so first bin a labelled history.
    bins = calibrate(simulate_history(random.Random(107)))
    total = sum(b["count"] for b in bins)
    rows = []
    for b in bins:
        normal = action_costs(b["p_wrong"], COSTS[False])
        rows.append([f"{b['low']:.1f} to {b['high']:.1f}", b["count"], b["wrong"],
                     f"{100 * b['p_wrong']:.1f}% (up to {100 * b['p_upper']:.1f}%)",
                     f"{normal['answer']:.2f}", f"{normal['hedge']:.2f}", f"{normal['escalate']:.2f}",
                     min(normal, key=normal.get), decide(b["low"], True, bins)[0]])
    show.table(rows, ["confidence", "answers", "wrong", "P(wrong)", "answer", "hedge", "escalate",
                      "ordinary", "safety value"])
    show.note("Simulated history (seeded). The three cost columns are euros per answer for an ordinary "
              "question, from the owner's estimates in COSTS. Not a measurement of any model.")
    # THE RULE AND ITS BREAK-EVEN. Answer plainly while p x wrong is the smallest
    # cost; hedge while p x wrong_hedged + (1 - p) x friction is; else escalate.
    # Worked check: 40p = 10p + (1 - p) gives p = 1/31, about 3.2%.
    c = COSTS[False]
    answer_until = c["hedge_friction"] / (c["wrong"] - c["wrong_hedged"] + c["hedge_friction"])
    hedge_until = (c["handoff"] - c["hedge_friction"]) / (c["wrong_hedged"] - c["hedge_friction"])
    show.value("answer plainly while", f"P(wrong) < {100 * answer_until:.1f}%")
    if hedge_until < 1:
        show.value("hedge while", f"P(wrong) < {100 * hedge_until:.1f}%, escalate above that")
    else:       # a handoff that costs more than a hedged wrong answer: the two lines never cross
        show.value("hedge while", "P(wrong) is above that: at this handoff cost escalating never pays")
    safety_line = COSTS[True]["handoff"] / COSTS[True]["wrong"]
    show.value("safety value: answer if", f"the upper end of P(wrong) < {100 * safety_line:.1f}%, never hedge")
    count, wrong = Counter(), Counter()          # answers and wrong answers per action under the rule
    for b in bins:
        costs = action_costs(b["p_wrong"], c)
        count[min(costs, key=costs.get)] += b["count"]
        wrong[min(costs, key=costs.get)] += b["wrong"]
    rule_cost = (wrong["answer"] * c["wrong"] + wrong["hedge"] * c["wrong_hedged"]
                 + (count["hedge"] - wrong["hedge"]) * c["hedge_friction"] + count["escalate"] * c["handoff"])
    all_wrong = sum(b["wrong"] for b in bins)
    show.table([
        ["always answer", "100%", "0%", "0%", f"{100 * all_wrong / total:.1f}", f"{all_wrong * c['wrong'] / total:.2f}"],
        ["the rule above"] + [f"{count[action] / total:.0%}" for action in ("answer", "hedge", "escalate")]
        + [f"{100 * wrong['answer'] / total:.1f}", f"{rule_cost / total:.2f}"],
    ], ["policy (ordinary questions)", "answered", "hedged", "escalated",
        "plain wrong answers per 100", "euros per question"])
    show.say("""
        Always answering shows every wrong answer as if it were sure. The rule
        answers plainly where the measured error rate is low, hedges the middle
        and hands over the rest. The costs set the lines, so a safety value gets
        a far stricter one than a price. Here no bin has enough graded answers to
        clear it: torque questions go to a mechanic until the history says otherwise.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Live: three samples, three signals, one decision")
    # A model is in the loop here. Each question goes through the REPAIRED
    # pipeline, then to the model three times. Samples differ because model
    # output varies from run to run (lesson 1.2). The temperature makes a local
    # model vary more; chat() does not send it to Claude. Replies are parsed.
    live = load_json("07_live_questions.json")
    provider = None
    if current_provider() == "claude":
        ceiling = "check the price of your model"
        if claude_model() in pricing.MODELS:
            ceiling = f"at most about ${pricing.cost_usd(claude_model(), input_tokens=12 * 700, output_tokens=12 * 600):.2f}"
        if not show.confirm(f"Step 8 sends 12 small requests to {claude_model()} ({ceiling} at list price) - send them?"):
            provider = "offline"
    gap_log, decisions = [], Counter()
    for item in live["questions"]:
        run = run_pipeline(item["question"], documents, REPAIRED)
        show.value(item["id"], item["question"])
        if run["share"] < RETRIEVAL_FLOOR:
            # DOOR 1 to "I could not find it": the retriever found nothing worth
            # sending, so the model is not asked at all. Cheapest and safest.
            action, calls, shown = "not_found", 0, NOT_FOUND_TEXT
            reason = f"retrieval score {run['share']:.2f} is below the floor of {RETRIEVAL_FLOOR}"
        else:
            passages = "\n".join(f'<passage id="{pid}">{text}</passage>' for pid, text in run["passages"].items())
            messages = [{"role": "user", "content": f"<passages>\n{passages}\n</passages>\n\nQuestion: {item['question']}"}]
            samples = []
            for scripted in item["offline_samples"]:
                reply = chat(messages, system=ANSWER_RULES, max_tokens=600, temperature=0.8,
                             offline=scripted, provider=provider)
                # A reply cut off at max_tokens (or refused) is not an answer: no claims.
                samples.append(parse_reply(reply.text if reply.stop_reason == "end_turn" else ""))
            show.reply(reply, label="third sample")
            calls = len(samples)
            votes = Counter(signature(sample) for sample in samples)
            majority, top_votes = votes.most_common(1)[0]
            chosen = next(sample for sample in samples if signature(sample) == majority)
            agreement = top_votes / len(samples)
            coverage = check_contract(chosen, run["passages"])["coverage"]
            confidence = min(run["share"], coverage, agreement)
            show.value("the samples say", ", ".join(f"{times} x [{value}]" for value, times in votes.items()))
            if majority == SENTINEL:
                # DOOR 2: the model itself says the passages do not hold the answer.
                action, shown = "not_found", NOT_FOUND_TEXT
                reason = f"{top_votes} of {len(samples)} samples say {SENTINEL} (retrieval score {run['share']:.2f})"
            elif coverage < 1:
                # DOOR 3: the answer fails the contract. Never show it; a person takes over.
                action, shown = "escalate", "(answer not shown) passed to the service desk"
                reason = f"citation coverage {coverage:.2f}: the contract rejects the answer"
            else:
                action, p_wrong = decide(confidence, item["high_stakes"], bins)
                reason = (f"retrieval {run['share']:.2f}, coverage {coverage:.2f}, agreement {agreement:.2f}: "
                          f"confidence {confidence:.2f}, P(wrong) {100 * p_wrong:.1f}%")
                text = " ".join(claim["text"] for claim in chosen["claims"])
                shown = {"answer": text,
                         "hedge": text + " Please confirm this at the service desk before you rely on it.",
                         "escalate": "(answer not shown) passed to a mechanic"}[action]
        show.value("signals", reason)
        show.value("decision", f"{action.upper()}  (model calls: {calls})")
        show.note(f"the customer sees: {shown}")
        print()
        decisions[action] += 1
        if action == "not_found":
            gap_log.append({"question": item["question"], "why": reason})
    show.value("decisions", dict(decisions))
    # L2 is hedged although its samples agree and every claim is cited: its answer
    # needs two chunks and the retrieval score looks at the best one only. Every
    # signal has a blind spot, which is why the thresholds come from graded data.
    # THE GAP LOG. Every "could not find it" is a question the documents did not
    # answer: the content owner's to-do list, and the only real fix for W1.
    (OUTPUT / "gap_log.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in gap_log), encoding="utf-8")
    show.value("gap log", f"{len(gap_log)} questions written to .lab_output/lesson_10_7/gap_log.jsonl")
    if (provider or current_provider()) != "offline":
        show.note("A real model answered, so decisions depend on it (compare with --offline). A reply "
                  "that ignores the CLAIM / QUOTE format has coverage 0 and is escalated, not shown.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. In Claude's API: citations and search result blocks")
    # The CLAIM / QUOTE format works on any model. Its weak point is rule 4: a
    # model can mistype or invent a quote. The Claude API removes that failure.
    # Send each passage as a `search_result` block with citations enabled (or a
    # whole document as a `document` block, lesson 3.7) and the reply is a list
    # of text blocks, each with a `citations` list. The API extracts `cited_text`
    # from what YOU sent: a valid pointer, and not billed as output tokens.
    example = live["search_result_example"]
    run = run_pipeline(example["question"], documents, REPAIRED)
    results = search_result_blocks(run)
    request = claude_request([{"role": "user", "content": results[:1] + [{"type": "text", "text": example["question"]}]}],
                             system="Answer only from the search results. If they do not hold the answer, say so.",
                             max_tokens=1024)
    show.data(request, f"messages.create(...) arguments, shown not sent (first of {len(results)} search results)")
    show.note("RECORDED EXAMPLE (illustrative, not a measurement) of one cited text block of the reply:")
    show.data(example["content"][1])
    checked, problems = check_api_citations(example["content"], results)
    show.value("citations checked", f"{checked} in the whole reply (one block shown above), problems: {problems or 'none'}")
    # Rules from the documentation that shape a design:
    #  * search_result citations are OFF by default. Within one request all
    #    search results must use the same setting, and so must all documents.
    #    With the web search tool in the request they must be enabled.
    #  * Claude cites whole content blocks of a search result, never part of
    #    one. One sentence per block (as here) gives sentence-level citations.
    #  * search_result blocks go in a user message or inside a tool_result.
    #  * Citations cannot be combined with structured outputs: a request with
    #    citations enabled and output_config.format gets a 400 error.
    #  * Managed Agents: document citations are not available; search results
    #    are accepted in tool results, but agent.message events carry no citations.
    show.table([
        ["the quote exists in what was sent", "the API (valid pointers)", "rules 2 and 4 of the contract"],
        ["every factual sentence is cited", "you", "coverage: text blocks with no citations"],
        ["the cited text supports the claim", "you", "number check, graded samples (13.3)"],
        ["the right passage was retrieved", "you", "stage tests 1 to 5 of this lesson"],
        ["'not found' is said when it should be", "you", "prompt, retrieval floor, the gap log"],
        ["your stored copy still matches", "you", "compare cited_text with your index"],
    ], ["property", "who guarantees it", "how it is checked"])

    # ----------------------------------------------------------------- 10 --
    show.step("10. Web search: an allowlist, a cap, and an audit of what was cited")
    # When the corpus is the web, retrieval is a SERVER TOOL: one entry in
    # `tools`, no handler in your code. Anthropic runs the searches and the
    # reply carries server_tool_use blocks (the queries), web_search_tool_result
    # blocks (url, title, page_age, encrypted_content) and text blocks whose
    # citations are of type web_search_result_location (url, title, cited_text
    # of up to 150 characters). Citations are always on for web search.
    #   allowed_domains / blocked_domains  one or the other, never both (400).
    #       Bare domains, no scheme. A domain covers its subdomains. A path
    #       ("site.example/recalls") covers what lies under it. Wildcards only
    #       in the path. Must fit inside any organisation-level domain list.
    #   max_uses  the most searches in one turn. A failed search counts too.
    #       When Claude calls the tool directly (the default before
    #       web_search_20260209, so also here), going over it returns an error
    #       RESULT (error_code "max_uses_exceeded") inside a 200 response.
    #       When it searches from code execution, that run ends with an error.
    # Each search is billed on top of tokens (see the pricing page), except a
    # search that fails with an error: it is not billed, yet it counts against
    # max_uses. usage.server_tool_use.web_search_requests is the meter. Tool
    # versions from web_search_20260209 on search through code execution
    # unless "allowed_callers" is ["direct"].
    web = load_json("07_web_search_recorded.json")
    tool, policy, response = web["deployed_tool"], web["approved_policy"], web["recorded_response"]
    show.data(claude_request([{"role": "user", "content": web["question"]}], tools=[tool], max_tokens=2048)["tools"],
              "the tools entry that was deployed (shown, not sent)")
    careless = {"allowed_domains": ["https://veloparts.example", "*.kettlewheel.example", "bikes\u0430fety.example"],
                "blocked_domains": ["forum.pedaltalk.example"]}
    for problem in domain_list_problems(careless):
        show.note(f"a careless list: {problem}")
    # THE AUDIT. Why check when the API filters? Because the API enforces the
    # list it was SENT. The audit compares what was cited with the list that
    # was APPROVED, and so finds configuration drift.
    show.note(f"RECORDED EXAMPLE (illustrative, not a measurement): the response to {web['question']!r}")
    audit = audit_web_search(response, tool, policy)
    show.table(audit["rows"], ["cited URL", "in results", "deployed list", "approved"])
    show.value("searches / billed / cap", f"{audit['searches']} / {audit['billed']} / {tool['max_uses']}")
    show.value("cited outside the policy", f"{len(audit['outside_policy'])} of {len(audit['rows'])}")
    show.value("deployed, not approved", sorted(set(tool["allowed_domains"]) - set(policy["allowed_domains"])))
    capped = audit_web_search({"content": response["content"] + [web["cap_error_block"]]}, tool, policy)
    show.value("with a capped search", f"errors found: {capped['errors']}")
    show.say("""
        Every citation points at a URL the search returned, and the deployed list
        allowed them all. The approved policy did not: someone widened
        "bikesafety.example/recalls" to the whole site and added a forum. The API
        did what it was told. Only the comparison with the approved list shows it.
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system")
    metrics = {"wrong answers by first failed stage": dict(tally),
               "share where evidence never reached the prompt": round(never_seen / len(cases), 2),
               "contract rejection rate on reported answers": round(len(caught) / len(cases), 2),
               "live decisions": dict(decisions),
               "web citations outside the approved policy": len(audit["outside_policy"])}
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    show.table([
        ["first failed stage, per reviewed wrong answer", "weekly", "where the next fix goes"],
        ["citation coverage and rejection rate", "every answer", "a rise means prompt or model drift"],
        ["not-found rate and the gap log", "every answer", "missing documents, or broken retrieval"],
        ["error rate per confidence bin", "graded sample", "whether the thresholds still hold"],
        ["hedge and escalation share", "every answer", "what the caution costs in staff time"],
        ["searches per answer, cap errors", "every answer", "cost, and a cap set too low"],
        ["cited URLs outside the approved list", "every answer", "configuration drift; should be 0"],
    ], ["measure", "on", "it tells you"])
    show.data(metrics, "this run (also saved to .lab_output/lesson_10_7/metrics.json)")

    show.takeaways([
        "A wrong answer has a first failed stage: corpus, chunking, matching, ranking, assembly, "
        "generation or citation. Test in that order and stop at the first failure. The tests need a "
        "labelled evidence sentence and a log of the ranked ids and of the context as sent.",
        "Fix at the stage where it started, one change at a time, then rerun every case: a fix can "
        "hide another fault or move a failure one stage downstream.",
        "Check citations as a contract before showing an answer. A valid citation proves a claim "
        "can be traced, not that the right passage was retrieved.",
        "Decide answer, hedge, escalate or not found from the weakest of retrieval score, citation "
        "coverage and sample agreement, with thresholds from measured error rates and stated costs.",
        "On Claude, search_result and document citations guarantee valid pointers; coverage, the "
        "not-found path and an audit of cited web URLs against the approved allowlist stay yours.",
    ])

    # TRY THIS
    # --------
    # 1. Add ("windows of 60 words", "chunking", {"chunk_words": 60}) to FIXES and
    #    run with --offline. In its row of step 5, W2's sentence is whole again.
    #    Why does it still not reach the prompt, and what happened to W4?
    # 2. In data/07_wrong_answers.json, change W7's quote so it reads "89 euros"
    #    as well. Which rule of the contract fires now? This is the failure the
    #    API's citations rule out and a prompt-only format cannot.
    # 3. In COSTS[False], set "handoff" to 12.0 (a busy desk) and read step 7
    #    again. Is there still an escalate line, and what happens to the lowest bin?
    # 4. In data/07_web_search_recorded.json, make the "allowed_domains" of
    #    "deployed_tool" equal to the approved list. Why is "deployed list" now NO twice?


if __name__ == "__main__":
    run_lesson(main)
