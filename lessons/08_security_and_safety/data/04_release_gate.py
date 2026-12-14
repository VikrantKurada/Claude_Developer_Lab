#!/usr/bin/env python3
"""04_release_gate.py - two PreToolUse hooks for lesson 8.4: a release gate
that asks for outside approval, and the guard that keeps the approval honest.

MODE release   matcher "mcp__release__deploy": one hook, every environment
    staging     the pipeline on main: allow. The pipeline on another branch:
                deny. A developer session: ask.
    production  needs a change ticket that is approved, by someone other than
                the requester, for exactly this version. Valid: ask (a person
                still confirms). Anything else: deny.
    other       deny. An environment nobody planned for is not a safe one.
MODE tickets   matcher "Write|Edit": exit 2 on any path under change_tickets/

READS FROM THE ENVIRONMENT, never from the tool input, because the model
writes the tool input: WORKSHOP_PIPELINE ("1" in the pipeline),
WORKSHOP_BRANCH, WORKSHOP_TICKET_DIR (the folder that holds the records; when
it is not set, change_tickets/ in the project, from CLAUDE_PROJECT_DIR).

EXIT CODES   0 with one JSON object on stdout; 2 when anything goes wrong.

Invented for teaching; not part of the sample workspace. Writes nothing.
"""
import json
import os
import re
import sys


def ticket_problem(number, version):
    """Return (record, None) for a usable ticket, else (None, what is wrong)."""
    # The number comes from the model and becomes a file name: check its shape
    # first, so "../../notes" cannot point the gate at another file.
    if not re.fullmatch(r"CHG-[0-9]{3,6}", str(number or "")):
        return None, "no change ticket number was given"
    folder = (os.environ.get("WORKSHOP_TICKET_DIR")
              or os.path.join(os.environ["CLAUDE_PROJECT_DIR"], "change_tickets"))
    path = os.path.join(folder, number + ".json")
    if not os.path.isfile(path):
        return None, "%s does not exist" % number
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    if record["status"] != "approved":
        return None, "%s is %s, not approved" % (number, record["status"])
    if record["approved_by"] == record["requested_by"]:
        return None, "%s was approved by the person who requested it" % number
    if (record["environment"], record["version"]) != ("production", version):
        return None, "%s covers %s on %s" % (number, record["version"], record["environment"])
    return record, None


def decide(tool_input):
    """Return (permissionDecision, reason)."""
    environment, version = tool_input["environment"], tool_input["version"]
    if environment == "staging":
        if os.environ.get("WORKSHOP_PIPELINE") != "1":
            return "ask", "Release %s to staging from this developer session?" % version
        if os.environ.get("WORKSHOP_BRANCH") == "main":
            return "allow", "Pipeline release of %s from main to staging." % version
        return "deny", ("Staging takes pipeline releases from main only. Merge the branch; "
                        "the pipeline on main will release it.")
    if environment == "production":
        record, problem = ticket_problem(tool_input.get("ticket"), version)
        if problem:
            return "deny", ("Production release refused: %s. Do not retry and do not edit ticket "
                            "records. Tell the user that %s needs an approved change ticket."
                            % (problem, version))
        return "ask", ("Release %s to PRODUCTION? %s: requested by %s, approved by %s. "
                       "Only a person may answer this."
                       % (version, record["ticket"], record["requested_by"], record["approved_by"]))
    return "deny", "Unknown environment '%s'. Use 'staging' or 'production'." % environment


def main():
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        if sys.argv[1] == "tickets":
            path = event["tool_input"]["file_path"].replace("\\", "/").lower()
            if "/change_tickets/" in path:
                print("Blocked: change tickets are written by the change system, never by an "
                      "agent. Ask a person to approve the change.", file=sys.stderr)
                sys.exit(2)
            sys.exit(0)
        decision, reason = decide(event["tool_input"])
    except Exception as error:  # fail closed, a damaged ticket record included
        print("release_gate: cannot check this call (%r)" % error, file=sys.stderr)
        sys.exit(2)
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": decision,
        "permissionDecisionReason": reason}}))


if __name__ == "__main__":
    main()
