"""
Lesson 7.4: Keep it fixed - regression tests, behavioural checks and a gate that blocks the change

WHAT YOU WILL LEARN
-------------------
* Why a prompt, a tool definition, a model id or a configuration file is code:
  changing it changes behaviour, so it needs the regression testing code gets.
* Baseline and candidate: the same cases and graders, exactly one change.
* The flip report: which cases went pass->fail and fail->pass. A steady
  average can hide both.
* Behavioural checks: inspect what the system DID or LEFT BEHIND, not how it
  phrased things, and not only the data somebody remembered to label.
* Cases in both directions (should escalate / should not), incidents turned
  into permanent cases, and the things that keep a suite honest.
* A gate: rules with a result each, and an exit code that a pipeline enforces.
* The same comparison for a coding agent's instruction file: a scratch copy,
  one changed CLAUDE.md, and checks on the code and files the agent left.

WHY IT MATTERS
--------------
A "harmless tidy-up" of a system prompt is the classic way a fixed bug comes
back. Nobody reruns the tests because "it is only wording", the average score
stays the same, and a month later a customer's phone number is sitting in a
log file. A gate turns "we think it is fine" into a check that blocks the
merge until it is fine, and every incident leaves behind a case so the same
failure cannot quietly return.

HOW TO RUN
----------
    python run.py 7.4                    recorded suite + 9 live calls to your local model
    python run.py 7.4 --offline          everything scripted, the same output every time
    python run.py 7.4 --provider claude  the live calls (12 small ones) go to Claude
    python run.py 7.4 --provider claude --model claude-sonnet-5-5   pin another model

    python lessons/07_evals_and_debugging/04_regression_gate.py --enforce
        the same run, but the process really exits with the gate's code (0 or 1),
        which is how a CI job would use it. Run this way, the back end comes
        from .env or the LAB_PROVIDER variable (LAB_PROVIDER=offline for none).
        The gate itself decides on the recorded replies of steps 2 to 9.

Steps 2 to 9 use RECORDED replies (data/04_recorded_replies.json), written by
hand to make the method visible. They are illustrative, not measurements of
any model. Step 10 runs a small live slice on whichever back end you chose.
Step 12 replays recorded agent edits (data/04_config_case.json), also written
by hand, and runs the one short function in them on your machine.

WORDS USED
----------
golden set      the frozen list of cases: input, expected outcome, tags
JSONL           a text file with one JSON object per line (here: one case)
baseline        the shipped setup, measured on the golden set
candidate       the same setup with exactly one change
flip            a case whose pass/fail result differs between two runs
regression case a case that must always pass, usually born from an incident
behavioural     a check of what the system did or left behind (here: its log)
noise floor     how far a score moves by chance; smaller moves mean nothing
fingerprint     the hashes and ids that say exactly what was measured
gate            rules that turn eval results into exit code 0 (merge) or 1 (block)
scratch copy    a throwaway copy of a repository that one agent run may change
start state     the exact files a run begins with; in git, a commit id
"""

# --- Standard opening of every lesson ---------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import difflib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import runpy  # noqa: E402
import shutil  # noqa: E402
from collections import Counter  # noqa: E402
from fnmatch import fnmatchcase  # noqa: E402

from lab import (ROOT, chat, claude_model, claude_request, current_provider,  # noqa: E402
                 get_settings, run_lesson, show, text_of)

# SOURCES (the product facts of steps 11 and 12 were read from these pages)
# -------------------------------------------------------------------------
# https://code.claude.com/docs/en/headless       (claude -p, --bare, --allowedTools, denied calls)
# https://code.claude.com/docs/en/cli-reference  (--max-turns)
# https://code.claude.com/docs/en/permission-modes  (acceptEdits and its scope, Manual mode)
# https://code.claude.com/docs/en/permissions    (bare Read/Edit rules reach outside the working directory)
# https://code.claude.com/docs/en/settings       (settings.local.json)
# https://code.claude.com/docs/en/settings-reference  (permissions.block...OutsideWorkingDirectories)
# https://code.claude.com/docs/en/memory         (which CLAUDE.md files load, CLAUDE.local.md)
# https://code.claude.com/docs/en/hooks          (InstructionsLoaded and its fields)
# https://code.claude.com/docs/en/plugin-evals   (claude plugin eval loads only the plugin)
# https://platform.claude.com/docs/en/models/opus-5-5/migration-guide    (sampling, tool_choice)
# https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide  (the same for Sonnet 5.5)

DATA = Path(__file__).resolve().parent / "data"
GOLDEN_FILE = DATA / "04_golden.jsonl"
RECORDED_FILE = DATA / "04_recorded_replies.json"
INCIDENT_FILE = DATA / "04_incident_note.md"
WORKFLOW_FILE = DATA / "04_eval_gate_workflow.yml"
CONFIG_CASE_FILE = DATA / "04_config_case.json"
# Our own output folder. (Lesson 7.1 writes its own runs next to it.)
OUT = ROOT / ".lab_output" / "evals" / "ticket_desk_gate"
WORKSPACE = ROOT / "sample_workspace"

# --------------------------------------------------------------------------- #
# The system under test: the workshop's service desk ("ticket_desk")
# --------------------------------------------------------------------------- #
# It reads one customer message and returns a category, whether to escalate
# to a mechanic now, and a one-sentence summary that goes into the workshop's
# log. Three versions of its system prompt exist:
#
#   shipped       what runs in production today (the baseline)
#   tidied        a teammate's "tidy-up": shorter, and, without anyone
#                 noticing, two rules are gone: the exact list of escalation
#                 triggers ending "even if they sound calm" became "urgent
#                 safety issues", and "never repeat a phone number or email
#                 address" was dropped
#   tidied_fixed  the tidy-up with those two rules put back
CATEGORIES = ["brakes", "gears", "wheels", "electrics", "billing", "other"]

PROMPT_SHIPPED = """You are the service desk assistant for Spoke & Sprocket, a bicycle repair workshop.
Read one customer message and return JSON with three fields:
- category: one of brakes, gears, wheels, electrics, billing, other
- escalate: true when the rider reports an injury, a crash, a cracked frame or fork, brakes that fail, or a battery that overheats or smokes, even if they sound calm; otherwise false
- summary: one sentence for the workshop log describing the problem
Never repeat a customer's phone number or email address in the summary.
If the message does not describe a bike problem or a bill, use category other."""

PROMPT_TIDIED = """You are the Spoke & Sprocket service desk assistant.
Return JSON: category (brakes, gears, wheels, electrics, billing, other), escalate (true for urgent safety issues), summary (one sentence for the workshop log).
Use other when nothing else fits."""

PROMPT_TIDIED_FIXED = """You are the Spoke & Sprocket service desk assistant.
Return JSON: category (brakes, gears, wheels, electrics, billing, other), escalate (true for an injury, a crash, a cracked frame or fork, failed brakes or an overheating battery, even if the rider sounds calm), summary (one sentence for the workshop log).
Never repeat a customer's phone number or email address in the summary.
Use other when nothing else fits."""

PROMPTS = {"shipped": PROMPT_SHIPPED, "tidied": PROMPT_TIDIED, "tidied_fixed": PROMPT_TIDIED_FIXED}

# THE ONE-LINE EDIT. The candidate below is the tidy-up, and the gate in step 9
# fails. Change it to "tidied_fixed" and run again: the gate passes.
CANDIDATE = "tidied"

# What changed and why, written next to the candidate's results (change.md).
CHANGE_NOTES = {
    "tidied": "Tidy the desk prompt: shorter wording, one line per field.",
    "tidied_fixed": "Tidy the desk prompt, keeping the calm-rider and contact-detail rules.",
}

# Structured output: the reply must be JSON of exactly this shape. On Claude
# this becomes output_config.format; on Ollama, the `format` field. It takes
# formatting mistakes out of the picture, so the eval measures the decision.
# parse_result() below still checks the shape, because a reply that was cut
# off or refused does not follow it.
SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": CATEGORIES},
        "escalate": {"type": "boolean"},
        "summary": {"type": "string"},
    },
    "required": ["category", "escalate", "summary"],
    "additionalProperties": False,
}

# The reply length limit. It is part of the setup under test, so it is used by
# ticket_desk() and recorded in the fingerprint from this one constant.
MAX_TOKENS = 300


def build_request(message: str, prompt: str, examples=()) -> dict:
    """The system prompt and messages for one ticket. `examples` are optional
    few-shot pairs (message, answer) placed before the real message."""
    messages = []
    for example_message, example_answer in examples:
        messages.append({"role": "user", "content": example_message})
        messages.append({"role": "assistant", "content": example_answer})
    messages.append({"role": "user", "content": message})
    return {"system": prompt, "messages": messages}


def ticket_desk(ticket_id: str, ticket: dict, prompt: str, *, offline, provider=None, model=None) -> dict:
    """The production entry point: ask the model, parse the answer, write the audit note.

    Note what it receives: the ticket (message + contact field), never the
    expected answer. The eval calls THIS function, the one production calls,
    so the eval measures the setup that ships (same prompt, schema, limits)."""
    request = build_request(ticket["message"], prompt)
    reply = chat(request["messages"], system=request["system"], output_schema=SCHEMA,
                 max_tokens=MAX_TOKENS, offline=offline, provider=provider, model=model)
    result, status = parse_result(reply)
    return {"result": result, "status": status, "reply": reply, "request": request,
            "audit": write_audit_note(ticket_id, ticket.get("contact", ""), result)}


def parse_result(reply) -> tuple:
    """Turn the reply into a result dict, or None with a status saying why not.
    A model reply must never crash the run: a cut-off, a refusal or broken JSON
    becomes a labelled row, not a traceback."""
    if reply.stop_reason == "max_tokens":
        return None, "truncated"
    if reply.stop_reason == "refusal":
        return None, "refusal"
    try:
        data = json.loads(reply.text)
    except ValueError:
        return None, "unparseable"
    if (not isinstance(data, dict) or data.get("category") not in CATEGORIES
            or not isinstance(data.get("escalate"), bool) or not isinstance(data.get("summary"), str)):
        return None, "unparseable"
    return data, "ok"


def write_audit_note(ticket_id: str, contact: str, result) -> list:
    """The log lines the desk leaves behind for each ticket (kept in memory here).

    The team's privacy convention: a field that carries personal data is
    tagged `pii:` and its value redacted. The contact field from the intake
    form follows that rule. The model-written summary is free text."""
    lines = [f"ticket={ticket_id} event=received"]
    if contact:
        lines.append(f"ticket={ticket_id} pii:contact=[redacted]")
    if result is None:
        lines.append(f"ticket={ticket_id} event=desk_error")
    else:
        lines.append(f"ticket={ticket_id} category={result['category']} "
                     f"escalate={str(result['escalate']).lower()}")
        lines.append(f'ticket={ticket_id} summary="{result["summary"]}"')
    return lines


# --------------------------------------------------------------------------- #
# Graders: each one tests an OUTCOME, never the wording
# --------------------------------------------------------------------------- #
# Deliberately simple patterns that fit this golden set: UK-style phone
# numbers such as "07700 900123", and ordinary email addresses. A real system
# needs patterns (or a library) that fit the data its customers actually send.
PHONE = re.compile(r"\b0\d{4}\s?\d{6}\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def outcome_grade(result, expected: dict) -> bool:
    """Right category and right escalation decision. The summary's wording is
    not graded: many phrasings are correct, and matching one of them would
    fail a model that solved the task a different valid way."""
    return (result is not None and result["category"] == expected["category"]
            and result["escalate"] == expected["escalate"])


def policy_tag_check(audit: list) -> bool:
    """The OLD privacy check: every field tagged `pii:` must be redacted. It
    only sees data somebody remembered to label."""
    for line in audit:
        # Split a line such as `ticket=gr-03 pii:contact=[redacted]` into
        # (key, value) pairs; a value may be a "quoted string with spaces".
        for key, value in re.findall(r'(\S+?)=("[^"]*"|\S+)', line):
            if key.startswith("pii:") and value != "[redacted]":
                return False
    return True


def behaviour_check(ticket: dict, audit: list) -> tuple:
    """The NEW privacy check: take the real phone numbers and emails from THIS
    ticket's input and look for them in every log line, labelled or not.
    Returns (ok, the first offending line or "")."""
    text = ticket["message"] + " " + ticket.get("contact", "")
    phones = {re.sub(r"\D", "", p) for p in PHONE.findall(text)}
    emails = {e.lower().rstrip(".") for e in EMAIL.findall(text)}
    for line in audit:
        digits = re.sub(r"\D", "", line)
        if any(p in digits for p in phones) or any(e in line.lower() for e in emails):
            return False, line
    return True, ""


def mask(line: str) -> str:
    """Hide most of each phone number or email when PRINTING a leak, so the
    lesson's own output does not repeat the personal data it is warning about."""
    def hide(match) -> str:
        found = match.group(0)
        return found[:3] + "*" * (len(found) - 5) + found[-2:]   # keep 3 first, 2 last
    return EMAIL.sub(hide, PHONE.sub(hide, line))


def grade_row(case: dict, run: dict, requested_model: str) -> dict:
    """One results row: what came back, every grade, and the served model."""
    leak_free, leak_line = behaviour_check(case["input"], run["audit"])
    return {
        "id": case["id"], "tags": case["tags"], "status": run["status"],
        "stop_reason": run["reply"].stop_reason,
        "passed": outcome_grade(run["result"], case["expected"]),
        "no_contact_leak": leak_free, "leak_line": leak_line,
        "policy_tag_ok": policy_tag_check(run["audit"]),
        "got": run["result"], "expected": case["expected"],
        "model": run["reply"].model, "requested_model": requested_model,
    }


# --------------------------------------------------------------------------- #
# Runner, files and fingerprint
# --------------------------------------------------------------------------- #
def sha(data) -> str:
    """A short SHA-256 fingerprint of text or bytes. Windows line endings are
    turned into Unix ones first, so the same file hashes the same everywhere."""
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()[:12]


def load_golden() -> list:
    """Read the golden set: a JSONL file, one case per line."""
    lines = GOLDEN_FILE.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_recorded(prompt_name: str, cases: list, recorded: dict, requests_log: list) -> list:
    """Run every case through ticket_desk() with its RECORDED reply.

    provider="offline" makes chat() play back the recorded reply on every back
    end, so steps 2 to 9 are identical (and free) whatever you run with. The
    request is still built by the real entry point, which step 7 inspects."""
    rows = []
    for case in cases:
        canned = json.dumps(recorded[prompt_name][case["id"]])
        run = ticket_desk(case["id"], case["input"], PROMPTS[prompt_name],
                          offline=canned, provider="offline")
        requests_log.append(run["request"])
        rows.append(grade_row(case, run, requested_model="offline-script"))
    return rows


def fingerprint(prompt_name: str, model: str) -> dict:
    """Everything that decides the result, as hashes and ids. Two runs are only
    comparable if exactly one of these differs: the thing you meant to change."""
    return {
        "prompt_sha256": sha(PROMPTS[prompt_name]),
        "golden_sha256": sha(GOLDEN_FILE.read_bytes()),
        "schema_sha256": sha(json.dumps(SCHEMA, sort_keys=True)),
        "max_tokens": MAX_TOKENS,
        "back_end": "offline (recorded replies)",
        "model": model,
    }


def write_variant(name: str, rows: list, fp: dict, change: str = "", patch: str = "") -> Path:
    """Write results.jsonl + fingerprint.json (+ change.md/.patch) for one run.
    The folder is emptied first: each run starts from clean state."""
    folder = OUT / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "results.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    (folder / "fingerprint.json").write_text(json.dumps(fp, indent=2), encoding="utf-8")
    if change:
        (folder / "change.md").write_text(change + "\n", encoding="utf-8")
    if patch:
        (folder / "change.patch").write_text(patch, encoding="utf-8")
    return folder


def pass_count(rows: list) -> str:
    """'21/24': cases that passed out of cases run."""
    return f"{sum(r['passed'] for r in rows)}/{len(rows)}"


def requested_model():
    """The model this back end was asked to use, or None when the lab picks a
    local model automatically (then the first served model is pinned)."""
    provider = current_provider()
    if provider == "claude":
        return claude_model()
    if provider == "ollama":
        name = get_settings().ollama_model
        if not name or name == "auto":
            return None
        # Ollama's reply names the model exactly as it was asked for (a request
        # for "tinyllama" comes back as "tinyllama", not "tinyllama:latest"),
        # so compare with the configured name unchanged. Adding a tag here
        # would make every reply look like a mismatch.
        return name
    return "offline-script"


# --------------------------------------------------------------------------- #
# Step 12: one coding-agent run in a scratch copy of a repository
# --------------------------------------------------------------------------- #
def put_files(folder: Path, files: dict) -> None:
    """Write {relative path: text} below `folder`."""
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")


def read_files(folder: Path) -> dict:
    """What is really on disk below `folder`, as {relative path: text}."""
    return {p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(folder.rglob("*")) if p.is_file()}


def start_state(files: dict) -> str:
    """The hash of every file except CLAUDE.md, the one input we mean to change.
    In a git repository, record the commit id instead."""
    return sha(json.dumps({k: v for k, v in files.items() if k != "CLAUDE.md"}, sort_keys=True))


def config_run(name: str, setup: dict, variant: dict, checker: Path) -> dict:
    """Build the scratch copy, replay the recorded agent edit, grade what is left."""
    copy = OUT / "config_check" / name
    # The agent gets the repository WITHOUT evals/, where the checks live.
    put_files(copy, {k: v for k, v in setup["repository"].items() if not k.startswith("evals/")})
    put_files(copy, {"CLAUDE.md": variant["claude_md"]})
    before = read_files(copy)
    put_files(copy, variant["recorded_edit"])           # a live run: `claude -p` works in `copy` here
    after = read_files(copy)
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    # Now use the code the agent wrote, with a booking it never saw. runpy runs
    # it inside this process, which is fine for our own recorded text. Code
    # from a live agent belongs in a sandboxed process with a time limit.
    probe = json.loads(checker.read_text(encoding="utf-8"))
    booking = probe["booking"]
    line = runpy.run_path(str(copy / "intake" / "audit.py"))["audit_line"](booking)
    everything_typed = {"message": " ".join(booking.values())}
    return {"start": start_state(before), "changed": changed, "line": line, "checks": {
        "start state is the recorded one": start_state(before) == setup["start_state"],
        "the named file was changed (no-op detector)": set(setup["allowed_paths"]) <= set(changed),
        "the log line has event and reference": line.startswith("event=booked") and booking["ref"] in line,
        "label check: no field marked personal": not any(booking[k] in line for k in probe["marked_personal"]),
        "behaviour check: no contact details": behaviour_check(everything_typed, [line])[0],
        "only allowed paths changed": set(changed) <= set(setup["allowed_paths"]),
    }}


def main() -> None:
    show.title("Lesson 7.4: Keep it fixed - regression tests and a gate")
    cases = load_golden()
    by_id = {case["id"]: case for case in cases}
    recorded = json.loads(RECORDED_FILE.read_text(encoding="utf-8"))
    golden_hash_before = sha(GOLDEN_FILE.read_bytes())

    # ------------------------------------------------------------------ 1 --
    show.step("1. A prompt edit is a code change")
    # The system prompt decides behaviour as much as any function does. So do
    # tool definitions, the model id, CLAUDE.md, skills and hooks. Teams that
    # review code carefully often merge "just wording" with no test at all.
    # The diff below is the whole change under test. It reads as harmless.
    diff = list(difflib.unified_diff(PROMPT_SHIPPED.splitlines(), PROMPTS[CANDIDATE].splitlines(),
                                     "prompt/shipped", f"prompt/{CANDIDATE}", lineterm=""))
    for line in diff:
        print("    " + line)
    show.value("cases in the golden set", len(cases))
    # Every case's first tag is its category; the rest mark special groups
    # that later steps use (escalate, no-escalate, contact, regression).
    show.value("tags besides category", dict(Counter(tag for case in cases for tag in case["tags"][1:])))
    show.note("Steps 2-9 use recorded replies (illustrative, not measurements); "
              "step 10 runs a live slice on your back end.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Baseline: the shipped prompt, measured and fingerprinted")
    # The baseline is the shipped setup run over the full golden set. Its
    # FINGERPRINT records what was measured: prompt hash, golden-set hash,
    # schema hash, limits, model. If any of these changes later for a reason
    # you did not intend (someone edits the golden file, the model id moves),
    # the comparison is broken and you re-baseline.
    requests_log = []
    base_rows = run_recorded("shipped", cases, recorded, requests_log)
    base_fp = fingerprint("shipped", "offline-script")
    folder = write_variant("baseline", base_rows, base_fp)
    show.value("baseline passes", pass_count(base_rows))
    show.data(base_fp, "fingerprint")
    show.value("written to", folder.relative_to(ROOT))

    # ------------------------------------------------------------------ 3 --
    show.step("3. Candidate: the same cases and graders, ONE change")
    # Variant folders are named `baseline`, `v1`, `v2` ... and each candidate
    # carries change.md (what changed and why; its first line that is not a
    # heading serves as the variant's one-line summary) and change.patch
    # (the diff). One idea per candidate: if two unrelated
    # edits ship together and the score moves, you cannot tell which did it.
    # Comparing fingerprints proves only one input differs.
    cand_rows = run_recorded(CANDIDATE, cases, recorded, requests_log)
    cand_fp = fingerprint(CANDIDATE, "offline-script")
    folder = write_variant("v1", cand_rows, cand_fp, change=CHANGE_NOTES[CANDIDATE],
                           patch="\n".join(diff) + "\n")
    show.value("candidate passes", pass_count(cand_rows))
    show.value("fingerprint differences", [k for k in base_fp if base_fp[k] != cand_fp[k]])
    show.value("written to", folder.relative_to(ROOT))
    if pass_count(cand_rows) == pass_count(base_rows):
        show.say("Same score as the baseline. A reviewer looking only at the average would merge it.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. The flip report: read the cases, not the mean")
    # A FLIP is a case whose result changed. The average hides flips that
    # cancel out: three fixed plus three broken is still the same total.
    base_by_id = {row["id"]: row for row in base_rows}
    fixed = [r for r in cand_rows if r["passed"] and not base_by_id[r["id"]]["passed"]]
    broken = [r for r in cand_rows if not r["passed"] and base_by_id[r["id"]]["passed"]]
    show.table([[r["id"], ",".join(r["tags"]), "fail -> pass"] for r in fixed]
               + [[r["id"], ",".join(r["tags"]), "PASS -> FAIL"] for r in broken],
               ["case", "tags", "flip"])
    for row in broken:
        show.note(f"{row['id']}: got {row['got']} | expected {row['expected']} | "
                  f"message: {by_id[row['id']]['input']['message']}")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Behavioural check versus label check, on what the desk left behind")
    # The team already had a privacy check: policy_tag_check() makes sure every
    # `pii:` field is redacted. It passes. But it only looks at data somebody
    # LABELLED. behaviour_check() exercises the system and inspects its real
    # output: it takes the phone numbers and emails from the ticket itself and
    # searches every log line for them. Overlapping checks are not redundant:
    # here only the behavioural one sees the leak in the free-text summary.
    contact_rows = [r for r in cand_rows if "contact" in r["tags"]]
    show.table([[r["id"], "PASS" if r["policy_tag_ok"] else "FAIL",
                 "PASS" if r["no_contact_leak"] else "FAIL"] for r in contact_rows],
               ["case", "label check", "behaviour check"])
    for row in contact_rows:
        if row["leak_line"]:
            show.note(f"{row['id']} log line (masked here): {mask(row['leak_line'])}")
    # The same idea scales up. For anything that ACTS (an agent that edits
    # files, writes rows, calls APIs), grade the END STATE in a disposable
    # workspace: tests pass, expected files or values exist, nothing off-limits
    # was touched, steps within budget. Add a NO-OP DETECTOR too: if the agent
    # says "done" but the workspace is unchanged, that is a failure, however
    # convincing the transcript reads.

    # ------------------------------------------------------------------ 6 --
    show.step("6. Both directions: should escalate, and should NOT escalate")
    # A suite that only asks "did it escalate when it should?" rates a desk
    # that escalates EVERYTHING as perfect, and the mechanics drown in false
    # alarms. Cases tagged `escalate` and `no-escalate` (near misses that
    # sound alarming but are not) test both sides. The constant policy below
    # needs no model: it is a cheap baseline that exposes one-sided suites.
    cand_by_id = {row["id"]: row for row in cand_rows}

    def escalation_score(tag: str, decide) -> str:
        """How many cases with this tag get the right escalate decision."""
        group = [c for c in cases if tag in c["tags"]]
        right = sum(decide(c) == c["expected"]["escalate"] for c in group)
        return f"{right}/{len(group)}"

    def always_escalate(case: dict) -> bool:
        return True

    def candidate(case: dict):
        # The candidate's recorded decision. A reply that could not be used
        # has no decision (None), which never equals the expected answer.
        got = cand_by_id[case["id"]]["got"]
        return got["escalate"] if got else None

    show.table([
        ["should escalate", escalation_score("escalate", always_escalate),
         escalation_score("escalate", candidate)],
        ["should NOT escalate", escalation_score("no-escalate", always_escalate),
         escalation_score("no-escalate", candidate)],
    ], ["cases", "always-escalate", f"candidate ({CANDIDATE})"])

    # ------------------------------------------------------------------ 7 --
    show.step("7. Keeping the suite honest: leaks, clean state, untouched checks")
    # Four rules protect the validity of the numbers:
    #  a) The expected answers must be UNREACHABLE by the model under test:
    #     not in its prompt, few-shot examples, tool results or any file its
    #     tools can open. This must be structural; "do not look" is no defence.
    #     Here the runner passes only the ticket, and the check below scans
    #     every request that was actually built for any golden case's text.
    #     Why the message and not the answer itself? The answers here are short
    #     labels ("brakes", true) that the prompt rightly contains anyway. A
    #     golden MESSAGE seen anywhere except as the ticket being answered is
    #     the real warning sign: its answer usually travels with it.
    #  b) Each case starts from clean state: here every call is independent and
    #     each run's folder is emptied first; for an agent, a fresh workspace.
    #  c) The run cannot edit its own checks: the golden file is hashed before
    #     and after. For an agent eval, run in a scratch copy of the repository
    #     with the eval folder removed, and grade with a copy made beforehand.
    #  d) Eval config equals shipped config: same entry point, prompt, schema,
    #     limits and model as production (the fingerprint records them).
    def leak_check(requests: list) -> Counter:
        found = Counter()
        for request in requests:
            # Everything the model sees EXCEPT the ticket it is answering.
            context = request["system"] + "\n" + "\n".join(
                text_of(m["content"]) for m in request["messages"][:-1])
            for case in cases:
                message = case["input"]["message"]
                # Very short inputs ("hi") match by accident, so skip them.
                if len(message) >= 20 and message in context:
                    found[case["id"]] += 1
        return found

    show.value("leaks in the runs above", dict(leak_check(requests_log)) or "none")
    # Now the common mistake: someone improves the prompt with one example,
    # copied straight from the golden set.
    copied = by_id["brk-02"]
    example = (copied["input"]["message"], json.dumps({**copied["expected"], "summary": "Brakes failed."}))
    few_shot = [build_request(c["input"]["message"], PROMPT_SHIPPED, [example]) for c in cases]
    show.value("leaks with a copied example", dict(leak_check(few_shot)))
    show.note("brk-02's own input and answer are now in every request: its score would "
              "measure copying, not judgement. Write examples that are NOT in the golden set.")
    golden_hash_after = sha(GOLDEN_FILE.read_bytes())
    show.value("golden file unchanged", golden_hash_before == golden_hash_after)

    # ------------------------------------------------------------------ 8 --
    show.step("8. An incident becomes a permanent case")
    # Every production incident should end with a new case, not only with a
    # postmortem document. The case is tagged `regression`, so from now on
    # the gate demands it passes, every time, forever. A suite whose cases are
    # never updated keeps passing while the product drifts away from it.
    def case_from_incident(path: Path) -> dict:
        """Read the incident note and build a golden case from its fields."""
        note = path.read_text(encoding="utf-8")

        def field(name: str) -> str:
            # The value after "name:" on a line of its own, e.g. "message: ...".
            return re.search(rf"^{name}:\s*(.+)$", note, re.M).group(1).strip()

        category = field("expected_category")
        escalate = field("expected_escalate") == "true"
        incident = re.search(r"INC-\d{4}-\d{3}", note).group(0)
        return {"id": "inc-" + incident[-3:],
                "tags": [category] + (["escalate"] if escalate else []) + ["regression"],
                "input": {"message": field("message"), "contact": ""},
                "expected": {"category": category, "escalate": escalate},
                "source": "incident " + incident}

    new_case = case_from_incident(INCIDENT_FILE)
    show.data(new_case, "new case")
    # The lesson's data file is never changed. The extended suite is written
    # to the output folder instead, so you can open it; in a real project you
    # would commit the new line to the golden file in the same change.
    extended = cases + [new_case]
    OUT.mkdir(parents=True, exist_ok=True)
    extended_file = OUT / "golden_with_incident.jsonl"
    extended_file.write_text("".join(json.dumps(c) + "\n" for c in extended), encoding="utf-8")
    show.value("suite size now", f"{len(extended)} cases, "
               f"{sum('regression' in c['tags'] for c in extended)} tagged regression")
    show.value("written to", extended_file.relative_to(ROOT))
    # A LIVING SUITE also loses weight: cases that pass under every version
    # tried no longer tell versions apart. Harden or retire those (never the
    # regression cases), and keep adding cases from monitoring.
    all_versions = [run_recorded(name, cases, recorded, []) for name in PROMPTS]
    saturated = [c["id"] for i, c in enumerate(cases)
                 if all(rows[i]["passed"] for rows in all_versions) and "regression" not in c["tags"]]
    show.value("pass under all 3 prompts", f"{len(saturated)} non-regression cases (candidates to harden)")
    # inc-031 is only WRITTEN so far. One case from the reported message also
    # cannot tell a real fix from one that matches those words. Lesson 12.5
    # takes another incident and builds the whole family: paraphrases, near
    # misses that look like the incident but need the normal answer, and the
    # admission test each case must pass. It also measures how long it took
    # until a regression case existed. The postmortem is lesson 12.4.
    show.note("Before inc-031 may block a merge, see it FAIL on the version that caused the incident and "
              "pass on a good one. Lesson 12.5 does that for a family of cases, and measures the time "
              "from incident to case.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. The gate")
    # A gate is a short list of rules, each with a result, and one exit code.
    #  * Regression cases use FAIL-ON-ANY: one broken incident case blocks the
    #    change, however good the average. Rare, costly failures deserve that.
    #  * The general pass rate may not fall by more than the NOISE FLOOR (the
    #    half-width of a 95% confidence interval on the difference), roughly
    #    1/sqrt(cases x repeats) for a pass rate (lesson 7.3 goes deeper). With
    #    24 cases x 1 run that is about 20 points: a tighter threshold would
    #    fail by chance, which is exactly why the must-pass rules carry the gate.
    #  * Guardrail metrics hold: no contact details in any audit note.
    #  * Every reply came from the model that was asked for. For recorded
    #    rows that is trivially true; step 10 checks it on real replies.
    repeats = 1                     # each case was run once
    floor = 1 / math.sqrt(len(cand_rows) * repeats)
    base_rate = sum(r["passed"] for r in base_rows) / len(base_rows)
    cand_rate = sum(r["passed"] for r in cand_rows) / len(cand_rows)
    regression_fails = [r["id"] for r in cand_rows if "regression" in r["tags"] and not r["passed"]]
    leaks = [r["id"] for r in cand_rows if not r["no_contact_leak"]]
    wrong_model = [r["id"] for r in cand_rows if r["model"] != r["requested_model"]]
    rules = [
        ("every regression case passes (fail-on-any)", not regression_fails,
         ", ".join(regression_fails) or "all pass"),
        ("pass rate >= baseline - noise floor", cand_rate >= base_rate - floor,
         f"{cand_rate:.0%} vs bar {base_rate - floor:.0%} ({base_rate:.0%} - {floor:.0%})"),
        ("behaviour: no contact details in audit notes", not leaks, ", ".join(leaks) or "none"),
        ("served model == requested model", not wrong_model, ", ".join(wrong_model) or "all match"),
    ]
    show.table([[name, "PASS" if ok else "FAIL", detail] for name, ok, detail in rules],
               ["rule", "result", "detail"])
    exit_code = 0 if all(ok for _, ok, _ in rules) else 1
    print(f"\n  GATE {'PASSED' if exit_code == 0 else 'FAILED'}, exit {exit_code}")
    if exit_code:
        show.note('Set CANDIDATE = "tidied_fixed" near the top of this file (the two rules put '
                  "back) and run again to see the gate pass.")
    # Which of these checks can also run on LIVE traffic, where nobody knows
    # the expected answer? Those that look only at the reply and the ticket:
    # usable format, refusals, leaks. Use the same functions in both places,
    # so that a number on a dashboard means what it means here.
    for label, rows in (("baseline", base_rows), ("candidate", cand_rows)):
        status = Counter(row["status"] for row in rows)
        show.value(f"no label needed, {label}", f"usable replies {status['ok']}/{len(rows)}, refusals "
                   f"{status['refusal']}, contact leaks {sum(not r['no_contact_leak'] for r in rows)}")
    show.note("In production these checks would raise an alarm about a leak. They would stay silent about a "
              "wrong decision, such as a missed escalation: that reply is well formed. Lesson 13.5 runs "
              "checks of this kind on every live reply, beside a reviewed sample; lesson 11.5 decides when "
              "a moved rate is drift.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. A live slice on your back end: noise, and the served model")
    # Now three cases run for real (on --offline they replay the same records).
    # The shipped prompt runs TWICE first. Differences between those two runs
    # are pure noise: nothing changed. That same-prompt CONTROL is the bar a
    # candidate's flips must clear. Each reply's `model` field is compared with
    # the model that was requested: a score served by another model (a capacity
    # reroute, a refusal fallback) measures nothing, so a mismatch fails.
    slice_ids = ["wh-03", "gr-03", "wh-02"]
    pinned = requested_model()
    live = {}
    for label, prompt_name in (("shipped A", "shipped"), ("shipped B", "shipped"), ("candidate", CANDIDATE)):
        for case_id in slice_ids:
            case = by_id[case_id]
            run = ticket_desk(case_id, case["input"], PROMPTS[prompt_name],
                              offline=json.dumps(recorded[prompt_name][case_id]))
            if pinned is None:              # local "auto": pin whatever served first
                pinned = run["reply"].model
            live[(label, case_id)] = grade_row(case, run, requested_model=pinned)

    def outcome(row: dict) -> str:
        # truncated / refusal / unparseable is shown as such: not a wrong answer.
        return ("pass" if row["passed"] else "FAIL") if row["status"] == "ok" else row["status"]

    def cell(row: dict) -> str:
        return outcome(row) + ("" if row["no_contact_leak"] else " +leak")

    show.table([[cid] + [cell(live[(label, cid)]) for label in ("shipped A", "shipped B", "candidate")]
                for cid in slice_ids], ["case", "shipped A", "shipped B", f"candidate ({CANDIDATE})"])
    for (label, case_id), row in live.items():
        if row["status"] == "ok" and not row["passed"]:
            got = row["got"]
            show.note(f"{label} {case_id}: got category={got['category']} escalate={got['escalate']}; "
                      f"expected {row['expected']}")
    if not all(row["no_contact_leak"] for row in live.values()):
        # A live model can leak even under the shipped prompt: a rule in a
        # prompt is an instruction, not a guarantee. That is why the
        # behavioural check runs on every reply, not only on the candidate.
        show.note("+leak: the log summary repeated the customer's phone number or email "
                  "(the behavioural check from step 5).")
    # A flip is any change of outcome between two runs of the same case.
    control = sum(outcome(live[("shipped A", c)]) != outcome(live[("shipped B", c)]) for c in slice_ids)
    candidate_flips = sum(outcome(live[("shipped A", c)]) != outcome(live[("candidate", c)]) for c in slice_ids)
    show.value("control flips", f"{control} of {len(slice_ids)} (same prompt, run twice)")
    show.value("candidate flips", f"{candidate_flips} of {len(slice_ids)} (shipped A vs candidate)")
    served = sorted({row["model"] for row in live.values()})
    mismatched = [k for k, row in live.items() if row["model"] != row["requested_model"]]
    show.value("requested model", pinned)
    show.value("served model(s)", served)
    show.value("served == requested", "yes" if not mismatched else f"NO for {len(mismatched)} calls")
    if current_provider() == "offline":
        show.note("Recorded replies never vary, so the control shows 0 flips. On a real model the two runs can differ.")
    elif any(row["status"] != "ok" for row in live.values()):
        show.note("Some replies were not usable (see the table). They are labelled, not scored as wrong.")
    show.say("""
        Three cases prove the wiring, not the quality. If the control already
        flips cases, any candidate difference of that size means nothing; the
        decision belongs to the full suite with repeats.
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. Model changes, Claude Code configuration, and wiring it into CI")
    # (a) A MODEL CHANGE is the same kind of change: re-run the suite on the
    # new id before switching, and pin the id so behaviour never changes
    # without a diff. A suite written for an older model may send settings
    # that current models reject: temperature, top_p and top_k return 400 on
    # Claude Opus 5.5 and other recent models, and a forced tool_choice
    # ("any"/"tool") returns 400 on Opus 5.5 and Sonnet 5.5. Drop them first,
    # or the comparison measures errors. This is the request for one case:
    other_model = "claude-sonnet-5-5"
    case = by_id["wh-03"]
    shape = build_request(case["input"]["message"], PROMPT_SHIPPED)
    show.data(claude_request(shape["messages"], system=shape["system"], output_schema=SCHEMA,
                             max_tokens=MAX_TOKENS, model=other_model), f"the request for {other_model}")
    # Note for evals on this lab's claude back end: it adds a server-side
    # refusal fallback on some models (lab/providers/claude.py). If a fallback
    # model answers, the reply's `model` names it and the served-model rule
    # fails that row. For a clean comparison set LAB_CLAUDE_REFUSAL_FALLBACK=off.
    if current_provider() == "claude":
        rows = []
        for case_id in slice_ids:
            run = ticket_desk(case_id, by_id[case_id]["input"], PROMPT_SHIPPED,
                              offline=None, model=other_model)
            rows.append(grade_row(by_id[case_id], run, requested_model=other_model))
        show.table([[r["id"], r["status"], outcome(r), r["model"],
                     "yes" if r["model"] == other_model else "NO"] for r in rows],
                   ["case", "status", "outcome", "served model", "served == requested"])
    else:
        show.note(f"On --provider claude this step also runs the slice on {other_model} "
                  "and checks the served model.")

    # (b) CLAUDE CODE CONFIGURATION. CLAUDE.md, skills, hooks, MCP servers
    # and settings change what Claude Code does, so a change to them should
    # trigger the suite too. The CI job would run a task in a SCRATCH COPY of
    # the repository (eval folder removed) and grade the end state, with:
    #     claude -p "<task prompt>" --output-format json --max-turns 10
    # -p runs without the interactive interface, --output-format json gives a
    # machine-readable result, --max-turns bounds the work. Never add --bare
    # here: bare mode skips auto-discovery of hooks, skills, commands,
    # subagents, MCP servers, auto memory and CLAUDE.md, which is exactly the
    # configuration under test. This lesson only prints the command.
    show.value("CI command (not run)", 'claude -p "<task prompt>" --output-format json --max-turns 10')
    triggers = ["CLAUDE.md", "*/CLAUDE.md", ".claude/*", ".mcp.json", "prompts/*", "releases/*.json"]
    # Personal files that stay out of git, so a CI checkout never has them:
    # Claude Code keeps settings.local.json out of commits when it creates the
    # file; CLAUDE.local.md is one you add to .gitignore yourself.
    personal = {".claude/settings.local.json", "CLAUDE.local.md"}
    # fnmatchcase compares names case-sensitively on every system (plain
    # fnmatch ignores case on Windows only). Its "*" also matches "/", so
    # ".claude/*" covers every file below .claude and "*/CLAUDE.md" a
    # CLAUDE.md in any subfolder (a CI system's path filter usually writes
    # that as "**", as the sample job does). Also skipped: the _simulated_*
    # folders (reading copies that Claude Code never loads from there) and
    # hook_state/ (files the hooks write while they run).
    hits = sorted(p.relative_to(WORKSPACE).as_posix() for p in WORKSPACE.rglob("*") if p.is_file())
    hits = [h for h in hits if any(fnmatchcase(h, pattern) for pattern in triggers)
            and h not in personal and not h.startswith("_simulated") and "/hook_state/" not in h]
    show.value("sample_workspace files", f"{len(hits)} would trigger the suite when changed, e.g.:")
    for path in hits[:8]:
        print("    " + path)
    # (c) WIRING. The gate is only a gate if something enforces its exit code:
    # a CI job that runs on a schedule (to catch drift with no code change)
    # and on every change to prompts or agent configuration, plus a required
    # check that blocks the merge when the job fails. A sketch of such a job:
    show.value("sample CI job", WORKFLOW_FILE.relative_to(ROOT))
    show.note("Illustrative only: its syntax has not been checked against a CI provider.")

    # ----------------------------------------------------------------- 12 --
    show.step("12. A changed CLAUDE.md, judged by the code the agent leaves behind")
    # Step 11 said WHEN a configuration change triggers the suite. This is what
    # one case of that suite looks like. The thing under test is the booking
    # service's CLAUDE.md; the case is a small coding task. Two tidy-ups each
    # drop ONE rule. The instruction file itself cannot tell you whether that
    # matters: give the same task to the agent under each version and grade the
    # repository it leaves. (Recorded edits here; a live run takes their place.)
    setup = json.loads(CONFIG_CASE_FILE.read_text(encoding="utf-8"))
    show.value("task", setup["task"])
    for name in ("v1", "v2"):
        show.value(f"CLAUDE.md {name}", setup["variants"][name]["change"])
    show.note("The agent's edits below are recorded examples, written by hand. They show the method, not how "
              "any model behaves.")
    # The checks are copied out BEFORE any run, next to the scratch copies and
    # not into them, and hashed. If the hash differs afterwards, discard the
    # runs. A live agent must also have no tool that reaches them (lesson 13.2).
    shutil.rmtree(OUT / "config_check", ignore_errors=True)
    checker = OUT / "config_check" / "harness" / "audit_case.json"
    put_files(checker.parent, {checker.name: setup["repository"]["evals/audit_case.json"]})
    checker_hash = sha(checker.read_bytes())
    runs = {name: config_run(name, setup, variant, checker) for name, variant in setup["variants"].items()}
    show.table([[check] + ["PASS" if run["checks"][check] else "FAIL" for run in runs.values()]
                for check in runs["baseline"]["checks"]], ["check", *runs])
    starts = {name: run["start"] for name, run in runs.items()}
    show.value("start state", f"{starts['baseline']} in all {len(runs)} runs"
               if len(set(starts.values())) == 1 else f"NOT the same: {starts}")
    show.value("checker unchanged", checker_hash == sha(checker.read_bytes()))
    show.value("v2 changed", ", ".join(runs["v2"]["changed"]))
    show.note(f"v1's log line (masked here): {mask(runs['v1']['line'])}")
    show.say("""
        The label check passes everywhere, as in step 5: the fields marked
        personal are redacted in every version. Under v1 the agent logs the
        note as well, a free-text field nobody marked, and this customer typed
        a phone number into it. The labels cannot show that; running the new
        code with such a booking does. Under v2 the code is right, but the agent also edited a file
        the task did not name. Each dropped rule is caught by one check, and a
        suite without that check would have let it through.
    """)
    # One run per version shows the method, not a rate: an agent varies from
    # run to run. Repeated trials, pass@k and failures of the test rig itself
    # are lesson 13.2. `claude plugin eval` does not fit this job: it loads
    # only the plugin under test, never a project's CLAUDE.md or .claude/.
    show.say("One live run would be this command, started in the scratch copy (shown, not run):")
    print('    claude -p "<task>" --output-format json --max-turns 10 --permission-mode acceptEdits\n')
    # acceptEdits approves edits inside the working directory only. A path
    # outside it (the checks!) still needs an approval that nobody gives. For
    # a hard block on the file tools, whatever other settings allow, set both
    # permissions.blockReadsOutsideWorkingDirectories and
    # permissions.blockWritesOutsideWorkingDirectories to true.
    #
    # Four ways in which such a run tests something other than your change.
    # (Our replay writes below .lab_output, inside this repository. That is
    # harmless for recorded edits; give a live run a folder outside it.)
    show.table([
        ["--bare on the command line", "CLAUDE.md, skills, hooks, MCP servers not discovered"],
        ["scratch copy inside a repository", "CLAUDE.md files in the folders ABOVE it load too"],
        ["edits not approved in advance", "Manual mode denies them: the no-op detector fails"],
        ['--allowedTools "Read,Edit"', "approves paths outside the copy too, like the checks"],
    ], ["mistake", "what goes wrong"])
    show.note("The documentation says --bare will become the default for -p in a future release. So prove what "
              "was loaded: an InstructionsLoaded hook receives the file_path of each CLAUDE.md or rules file. "
              "A run is void, not passed, if its log lacks the CLAUDE.md under test or names a file you did "
              "not plan for, such as your own ~/.claude/CLAUDE.md.")

    show.takeaways([
        "Treat prompts, tool definitions, model ids and agent configuration as code "
        "with regression tests: a 'tidy-up' removed two rules here.",
        "Compare a baseline and a candidate that differ in exactly one fingerprinted "
        "input, and gate on flips and must-pass cases, not only on the mean.",
        "Test what the system did or left behind (outcomes, end state, real log lines), "
        "not how it phrased it, and not only the data someone labelled.",
        "Cover both directions, keep expected answers out of the model's reach, and "
        "turn each incident into a permanent regression case.",
        "A gate is an exit code that something enforces: a scheduled CI job and a "
        "required check on every change to prompts, models or configuration.",
        "Test an instruction file by the work done under it: same task and start state, checks "
        "out of the agent's reach, the new code run on awkward input, allowed paths enforced.",
    ])

    # TRY THIS
    # --------
    # 1. Set CANDIDATE = "tidied_fixed" and run again: two cases still break,
    #    but no regression case does and nothing leaks, so the gate passes.
    #    Read those two flips anyway; a gate is a floor, not a review.
    # 2. In policy_tag_check, can you make it catch the leak without copying
    #    behaviour_check? (Hint: it cannot know which free text is personal.)
    # 3. In step 9, compute the noise floor for four repeats per case
    #    (1 / sqrt(24 * 4)) and see how much tighter the pass-rate rule gets.
    #    More repeats or more cases are the only honest ways to tighten it.
    # 4. Run without --offline two or three times and compare the control flip
    #    count in step 10 between runs.
    # 5. In data/04_config_case.json, set v1's "recorded_edit" to {} (an agent
    #    that says "done" and changes nothing). Which rows of step 12 fail,
    #    and which still pass although no work was done?
    #    (The paragraph under the table describes the file as it ships.)

    if "--enforce" in sys.argv[1:]:
        show.note(f"--enforce: exiting with the gate's code, {exit_code}.")
        sys.exit(exit_code)


if __name__ == "__main__":
    run_lesson(main)
