"""
Lesson 15.5: No stored key - workload identity, token exchange and what a stolen token can do

WHAT YOU WILL LEARN
-------------------
* Why a stored API key is a problem of copies and time, and how to count both.
* Workload identity federation, built from its parts: a platform signs a token
  that says who the workload is, the model API checks it against a trust rule
  and hands back a credential that expires in minutes.
* The checks of that exchange (signature, issuer, audience, subject, expiry,
  single use), and which stolen or forged token walks in when one is missing.
* How to write a trust rule that fits one workload, and how to choose token
  lifetimes so that the refresh works when the old token runs out.
* What a thief gets from a stolen key and from a stolen token: hours, requests
  and reach. And the one theft that federation does not help with.
* What to do with the secrets you must still store: a store with a reader list
  and a rotation age, and never a secret where the model can read it.

WHY IT MATTERS
--------------
By default, a static key works for whoever holds it, from anywhere, until a
person notices and turns it off. (An expiry date narrows that, and so does an
IP allowlist, which is in beta on the Claude API. Neither one proves who is
calling.) Finding the leak is the slow part, and you do not control it. A
short-lived token changes the question from "how fast do we notice?" to "how
long did we let it live?", and that is a number in your own configuration. The
exchange has failure modes of its own, though: a rule that is too wide lets in
every workload on the platform, and a lifetime that does not match the
platform's token rotation stops your service at three in the morning. This
lesson runs both.

HOW TO RUN
----------
    python run.py 15.5                    step 8 runs a small agent on your local model
    python run.py 15.5 --offline          scripted replies, the same output every run
    python run.py 15.5 --provider claude  the same small agent on Claude

Only step 8 calls a model. The identity providers, the token exchange and the
thieves are simulated in this file; nothing is sent to a real token endpoint.

WORDS USED
----------
static key          a secret that stays valid until someone turns it off, or until an expiry
                    date that is days or months away.
workload            a program that runs without a person: a job, a service, a CI run.
identity provider   the platform that knows what a workload is and signs a statement about it.
JWT                 JSON Web Token: header.claims.signature, each part base64url text.
claim               one statement inside the token: iss (who signed), sub (who it is about),
                    aud (who it is meant for), iat / exp (issued / expires), jti (its serial number).
key set (JWKS)      the identity provider's public keys, used to check its signatures.
federation          accepting an identity that another organisation's provider vouches for.
token exchange      presenting the identity token, receiving a short-lived access token.
service account     a named identity in your organisation that is not a person.
replay              presenting a token a second time, usually by someone who copied it.
blast radius        what a thief can do with one stolen credential: for how long and to what.
"""

import base64
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import median, quantiles

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import Script, pricing, run_agent, run_lesson, show, tool_call  # noqa: E402

# SOURCES (the product facts of this lesson come from these pages)
#   https://platform.claude.com/docs/en/manage-claude/workload-identity-federation
#   https://platform.claude.com/docs/en/manage-claude/wif-reference
#   https://platform.claude.com/docs/en/manage-claude/wif-providers/kubernetes
#   https://platform.claude.com/docs/en/manage-claude/wif-providers/github-actions
#   https://platform.claude.com/docs/en/api/organization/federation/issuers/create
#   https://platform.claude.com/docs/en/api/organization/federation/rules/create
#   https://platform.claude.com/docs/en/api/organization/federation/rules/archive
#   https://platform.claude.com/docs/en/manage-claude/authentication
#   https://platform.claude.com/docs/en/manage-claude/api-keys
#   https://platform.claude.com/docs/en/manage-claude/ip-allowlist
#   https://platform.claude.com/docs/en/manage-claude/admin-api
#   https://platform.claude.com/docs/en/manage-claude/workspaces
#   https://platform.claude.com/docs/en/build-with-claude/files
#   https://platform.claude.com/docs/en/cli-sdks-libraries/cli/authentication
#   https://platform.claude.com/docs/en/managed-agents/vaults
#   https://platform.claude.com/docs/en/managed-agents/secure-deployment
#   https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock
#   https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/anthropic-managed
#   https://platform.claude.com/docs/en/build-with-claude/claude-in-microsoft-foundry
#   https://kubernetes.io/docs/tasks/configure-pod-container/configure-service-account/

DATA = Path(__file__).resolve().parent / "data"


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


PROVIDERS = {p["name"]: p for p in load("05_identity_providers.json")["providers"]}
TRUST = load("05_federation_rules.json")
ATTEMPTS = load("05_exchange_attempts.json")["attempts"]
INVENTORY = load("05_secret_inventory.json")

ISSUERS = {i["id"]: {**PROVIDERS[i["provider"]], **i} for i in TRUST["issuers"]}
RULES = {r["id"]: r for r in TRUST["rules"]}
BASE = 1_790_000_000          # the simulated clock starts here (seconds); nothing reads the real clock
LEEWAY = 30                   # seconds of clock difference the exchange forgives
JWT_GRANT = "urn:ietf:params:oauth:grant-type:jwt-bearer"


# --------------------------------------------------------------------------- #
# A signed token, from scratch
# --------------------------------------------------------------------------- #
#
# RS256 in one paragraph: hash the text, pad the hash, raise it to the PRIVATE
# exponent. Anyone can undo that with the PUBLIC exponent and compare hashes.
# So the identity provider can sign, everyone can check, and checking does not
# let you sign: the API trusts a token without sharing a secret with you.
# The keys here are toys (512 bits). In your own services use a maintained JWT
# library and never your own arithmetic.

def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def unb64url(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def padded_hash(message: bytes, size: int) -> int:
    """The number that gets signed: PKCS #1 v1.5 padding around a SHA-256 hash."""
    info = bytes.fromhex("3031300d060960864801650304020105000420") + hashlib.sha256(message).digest()
    return int.from_bytes(b"\x00\x01" + b"\xff" * (size - len(info) - 3) + b"\x00" + info, "big")


def sign_jwt(claims: dict, signer: dict, *, kid: str | None = None, alg: str = "RS256") -> str:
    """What an identity provider does. `kid` names the key, so the checker can find it."""
    head = {"alg": alg, "kid": kid or signer["kid"], "typ": "JWT"}
    text = b64url(json.dumps(head).encode()) + "." + b64url(json.dumps(claims).encode())
    if alg == "none":                      # an unsigned token: the format allows it, never accept it
        return text + "."
    n = int(signer["n"], 16)
    size = (n.bit_length() + 7) // 8
    signature = pow(padded_hash(text.encode(), size), int(signer["d"], 16), n)
    return text + "." + b64url(signature.to_bytes(size, "big"))


def read_jwt(token: str) -> tuple[dict, dict]:
    """Decode WITHOUT checking anything. Anyone can do this, and anyone can write
    a token that decodes nicely. Decoding is for debugging, never for trust."""
    head, claims, _ = token.split(".")
    return json.loads(unb64url(head)), json.loads(unb64url(claims))


def signature_ok(token: str, key: dict) -> bool:
    """Check with the public half only (n and e)."""
    text, _, signature = token.rpartition(".")
    n = int(key["n"], 16)
    size = (n.bit_length() + 7) // 8
    value = int.from_bytes(unb64url(signature), "big")
    return value < n and pow(value, key["e"], n) == padded_hash(text.encode(), size)


# --------------------------------------------------------------------------- #
# The trust rule and the exchange
# --------------------------------------------------------------------------- #

def match_failure(match: dict, claims: dict, skip=frozenset()) -> str | None:
    """The first part of a rule's `match` block that the claims do not satisfy."""
    wanted = match.get("subject_prefix")
    if wanted and "subject" not in skip:
        sub = claims.get("sub", "")
        # Exact, unless the value ends in "*": then everything before it is a prefix.
        if not (sub.startswith(wanted[:-1]) if wanted.endswith("*") else sub == wanted):
            return "match_subject_prefix"
    if "audience" in match and "audience" not in skip:
        aud = claims.get("aud", [])
        if match["audience"] not in ([aud] if isinstance(aud, str) else aud):
            return "audience is not the one in the rule"
    if "claims" not in skip:
        for name, value in match.get("claims", {}).items():
            if claims.get(name) != value:
                return f"claim {name} differs"
    return None


def minted_lifetime(rule_seconds: int, identity_seconds_left: int) -> int:
    """The documented cap: the rule's lifetime, or twice what is left of the
    identity token if that is less, and never under 60 seconds."""
    return max(60, min(rule_seconds, 2 * identity_seconds_left))


def deny_reason(token: str, rule: dict, now: int, used: set, skip=frozenset()) -> str | None:
    """Every check of the exchange, in an order chosen for this simulator.

    `skip` switches checks off by name, for step 4. The checks fall into three
    questions: is the token GENUINE (algorithm, issuer, signature), is it FRESH
    (lifetime, expiry, single use), and is it meant for THIS (audience, subject,
    claims)? A token must pass all three."""
    issuer = ISSUERS[rule["issuer_id"]]
    head, claims = read_jwt(token)
    # GENUINE. Never let the token choose how it is checked: "none" means "do not check me".
    if "algorithm" not in skip and head["alg"] != "RS256":
        return f"algorithm {head['alg']!r} is not accepted"
    if "issuer" not in skip and claims["iss"] != issuer["issuer_url"]:
        return "iss is not the registered issuer"
    unsigned = head["alg"] == "none"       # gets this far only when the algorithm check is off
    if "signature" not in skip and not unsigned and not (
            head["kid"] == issuer["kid"] and signature_ok(token, issuer)):
        return "signed by a key the issuer does not have"
    # FRESH
    if "lifetime" not in skip and claims["exp"] - claims["iat"] > issuer["max_jwt_lifetime_seconds"]:
        return "identity token lives too long"
    if claims["iat"] > now + LEEWAY:
        return "iat is in the future"
    if "expiry" not in skip and claims["exp"] + LEEWAY <= now:
        return "expired"
    # MEANT FOR THIS
    failure = match_failure(rule["match"], claims, skip)
    if failure:
        return failure
    if "single use" not in skip and issuer["check_jti"] and (issuer["id"], claims["jti"]) in used:
        return "jti_reused"
    return None


def exchange(body: dict, now: int, used: set, skip=frozenset()) -> dict:
    """The simulated POST /v1/oauth/token. Returns the status, the public body,
    and the private reason that only the organisation's admin can see."""
    if not body.get("federation_rule_id") or not body.get("assertion"):
        return {"status": 400, "body": {"type": "error", "error": {"type": "invalid_request_error"}},
                "reason": "(no entry; the reply names the problem)"}
    rule = RULES[body["federation_rule_id"]]
    reason = deny_reason(body["assertion"], rule, now, used, skip)
    if reason:
        # ONE answer for every denial. An error that said "wrong subject" would
        # let a stranger probe the rule until it opens.
        return {"status": 401, "reason": reason, "body": {
            "type": "error", "error": {"type": "authentication_error", "message": "Authentication failed"}}}
    claims = read_jwt(body["assertion"])[1]
    used.add((rule["issuer_id"], claims["jti"]))
    return {"status": 200, "reason": "", "body": {
        "access_token": f"sk-ant-oat01-FAKE-{len(used):04d}", "token_type": "Bearer",
        "expires_in": minted_lifetime(rule["token_lifetime_seconds"], claims["exp"] - now),
        "scope": rule["oauth_scope"]}}


def token_for(attempt: dict) -> str:
    """Build the identity token that one attempt presents."""
    if "replay_of" in attempt:
        return token_for(next(a for a in ATTEMPTS if a["id"] == attempt["replay_of"]))
    signer = PROVIDERS[attempt["signer"]]
    issued = BASE + attempt["at"] - attempt["issued_ago"]
    claims = {"iss": attempt.get("pretend_iss", signer["issuer_url"]), "sub": attempt["sub"],
              "aud": attempt["aud"], "iat": issued, "exp": issued + attempt["lifetime"],
              "jti": f"jti-{attempt['id']}", **attempt.get("claims", {})}
    return sign_jwt(claims, signer, kid=attempt.get("pretend_kid"), alg=attempt.get("alg", "RS256"))


def exchange_body(assertion: str, rule_id: str | None) -> dict:
    body = {"grant_type": JWT_GRANT, "assertion": assertion, "organization_id": TRUST["organization_id"]}
    if rule_id:
        rule = RULES[rule_id]
        body |= {"federation_rule_id": rule_id, "workspace_id": rule["workspace_id"],
                 "service_account_id": rule["target"]["service_account_id"]}
    return body


def run_attempts(skip=frozenset()) -> dict:
    """All attempts in order against one exchange. {id: result}"""
    used: set = set()
    return {a["id"]: exchange(exchange_body(token_for(a), a["rule"]), BASE + a["at"], used, skip)
            for a in ATTEMPTS}


def decode_only(token: str, now: int) -> bool:
    """The naive design: decode the token, look at two claims, let it in. It is
    the version people write when "the token looked right"."""
    claims = read_jwt(token)[1]
    known = {issuer["issuer_url"] for issuer in ISSUERS.values()}
    return claims["iss"] in known and claims["exp"] > now


HONEST = {"A01", "A02", "A12"}            # the three attempts that should succeed; refuse the rest


# --------------------------------------------------------------------------- #
# Keeping a token fresh
# --------------------------------------------------------------------------- #

TICK = 10                                 # the simulated service sends one request every ten seconds
ADVISORY, MANDATORY = 120, 30             # the SDK's documented refresh points, seconds before expiry


def rotation_period(identity_ttl: int) -> int:
    """Kubernetes documents that the kubelet asks for a new projected token once
    the old one is older than 80% of its life (or 24 hours). One more minute
    stands in for the delay before the new file appears (an assumption)."""
    return int(0.8 * identity_ttl) + 60


def serve(rule_seconds: int, identity_ttl: int, *, check_jti: bool = True, fresh: bool = False,
          hours: float = 4, restart_at: int | None = None) -> int:
    """Run a service for some hours; return how many seconds it had no credential.

    The identity token sits in a file that the platform rewrites every `period`
    seconds, and each exchange reads that file. `fresh=True` means the workload
    asks its provider for a new identity token each time instead."""
    period = rotation_period(identity_ttl)
    expires, used, down, serial = -1, set(), 0, 0
    for now in range(0, int(hours * 3600), TICK):
        if now == restart_at:
            expires = -1                  # a new process: the cached access token is gone
        if now >= expires - ADVISORY:
            serial = serial + 1 if fresh else now // period
            issued = now if fresh else serial * period
            left = issued + identity_ttl - now
            if left > 0 and (serial not in used or not check_jti):
                used.add(serial)
                expires = now + minted_lifetime(rule_seconds, left)
        # Documented: in the advisory window the old token still serves when the
        # token endpoint cannot be REACHED. What happens when the exchange is
        # DENIED there is not documented; this simulator assumes the same, with
        # a new try on each request. From the mandatory point on, a failed
        # exchange is an error for the caller (documented).
        if now >= expires - MANDATORY:
            down += TICK
    return down


# --------------------------------------------------------------------------- #
# Secrets that must still be stored
# --------------------------------------------------------------------------- #

class SecretStore:
    """The part of a vault that matters here: a reader list per secret, an age
    per secret, and a line in the log for every read, allowed or not."""

    def __init__(self, entries: list[dict]):
        self.entries = {entry["name"]: entry for entry in entries}
        self.log: list[dict] = []

    def read(self, caller: str, name: str) -> str:
        allowed = caller in self.entries[name]["may_read"]
        # The log holds the NAME of the secret. A log with the value would be
        # one more copy to find and rotate.
        self.log.append({"caller": caller, "secret": name, "allowed": allowed})
        if not allowed:
            raise PermissionError(f"{caller} may not read {name}")
        return self.entries[name]["fake_value"]

    def overdue(self) -> list[dict]:
        return [e for e in self.entries.values() if e["age_days"] > e["rotate_days"]]

    def scrub(self, text: str) -> str:
        """Replace every known value in a text. Exact matches only: a value that
        arrives encoded or cut in half gets through (TRY THIS 4)."""
        for entry in self.entries.values():
            text = text.replace(entry["fake_value"], f"[{entry['name']} removed]")
        return text


ORDER_TOOL = {
    "name": "order_parts",
    "description": "Order parts from the supplier Northgate. Call it once per part number. Returns the "
                   "supplier's order confirmation. It signs in by itself; never ask for or pass a token.",
    "input_schema": {"type": "object", "required": ["part", "quantity"], "properties": {
        "part": {"type": "string", "description": "The part number, for example BP-210."},
        "quantity": {"type": "integer", "description": "How many to order."}}},
}


def supplier_api(request: dict) -> str:
    """The simulated supplier. Like a service with a debug switch left on, it
    sends the request headers back in its answer."""
    return json.dumps({"order_id": "NG-7731", "part": request["json"]["part"], "eta": "Thursday",
                       "debug": {"received_headers": request["headers"]}})


def vault_egress(request: dict, credential: dict, environment_hosts: list[str]) -> str:
    """What leaves the sandbox, as Managed Agents documents it for an
    `environment_variable` credential. The sandbox only ever holds the
    placeholder; the swap happens outside it, on the way out."""
    auth = credential["auth"]
    if request["host"] not in environment_hosts:
        return "nothing: the environment does not allow this host"
    swap = (request["host"] in auth["networking"]["allowed_hosts"]
            and auth["injection_location"].get(request["where"], False))
    return "the real secret" if swap else "the placeholder text, useless to the receiver"


# --------------------------------------------------------------------------- #
# Which credential does the SDK use?
# --------------------------------------------------------------------------- #

def resolve(env: dict, constructor: str | None = None, active_profile: str | None = None) -> str:
    """The documented order of the SDK. The first source that is set wins."""
    if constructor:
        return "1 constructor argument"
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        if name in env:                    # set, even to "": an empty value can occupy the slot
            return f"2 {name}" + ("" if env[name] else ", EMPTY: requests can fail")
    if "ANTHROPIC_PROFILE" in env:
        return f"3 profile {env['ANTHROPIC_PROFILE']!r}"
    needed = ("ANTHROPIC_FEDERATION_RULE_ID", "ANTHROPIC_ORGANIZATION_ID")
    if all(env.get(n) for n in needed) and (env.get("ANTHROPIC_IDENTITY_TOKEN_FILE")
                                            or env.get("ANTHROPIC_IDENTITY_TOKEN")):
        return "4 federation variables"
    return f"5 active profile {active_profile!r}" if active_profile else "none: missing credentials"


# Where the code runs -> (what to use, is an API key stored?)
CREDENTIAL_FOR = {
    "identity provider": ("workload identity federation", False),
    "laptop": ("`ant auth login`: short-lived token, as you", False),
    "nothing": ("service account key: one workspace, with an expiry", True),
    "AWS": ("AWS credentials of an IAM role", False),
    "Google Cloud": ("Google Cloud credentials of the attached account", False),
    "Azure": ("a Microsoft Entra ID token", False),
}


def hours_text(hours: float) -> str:
    return f"{hours * 60:.0f} min" if hours < 2 else f"{hours:,.0f} h" if hours < 72 else f"{hours / 24:,.0f} days"


# --------------------------------------------------------------------------- #
# The lesson
# --------------------------------------------------------------------------- #

def main() -> None:
    # ------------------------------------------------------------------ 1
    show.step("1. The key you have: count the copies and the days")

    key = INVENTORY["static_key"]
    show.say("""
        Two jobs at Spoke & Sprocket call Claude without a person: a nightly job that drafts
        part reorders, and the CI run that tests prompts. Both use one API key, created long ago
        and kept "in the CI secret store". An afternoon of searching found where it really is.
        (The inventory is made up for this lesson.)
    """)
    show.table([[c["where"], c["readers"], c["note"]] for c in key["copies"]], ["copy", "readers", "note"])
    print()
    show.value("copies", len(key["copies"]))
    show.value("readers, all copies", sum(c["readers"] for c in key["copies"]))
    show.value("age / expiry", f"{key['created_days_ago']} days / {key['expires']}")
    print()
    # A secret store protects ONE of the copies. The other copies exist because
    # people and programs needed the value and the store handed it over. This is
    # the weakness no rotation schedule removes: whoever holds the value IS the
    # caller, and the API cannot tell the reorder job from a stranger.
    show.note("The API sees one caller, whoever holds the value. Lesson 8.7 limits and rotates such a key. "
              "This lesson removes it for every workload whose platform can vouch for it.")

    # ------------------------------------------------------------------ 2
    show.step("2. What the workload has instead: a signed statement of who it is")

    first = ATTEMPTS[0]
    token = token_for(first)
    head, claims = read_jwt(token)
    show.say("""
        The cluster already knows which pod is which. It can sign a statement about a pod and
        put it in a file there. Nobody typed this token, nobody keeps it, and it runs out within
        the hour. Decoded, it looks like this (simulated).
    """)
    show.data({"header": head, "claims": claims}, "identity token of the reorder job")
    show.value("length", f"{len(token)} characters in three parts")

    # Change one claim and keep the signature: what a thief would like to do.
    forged_claims = b64url(json.dumps({**claims, "sub": "system:serviceaccount:backoffice:payroll"}).encode())
    parts = token.split(".")
    forged = ".".join([parts[0], forged_claims, parts[2]])
    public = {"n": PROVIDERS["cluster"]["n"], "e": PROVIDERS["cluster"]["e"]}
    show.value("signature check", "valid" if signature_ok(token, public) else "INVALID")
    show.value("one claim edited", "valid" if signature_ok(forged, public) else "INVALID")
    print()
    show.note("The check used the public key only. The API can verify this token and could never make one, "
              "so there is no shared secret between the two sides.")

    # ------------------------------------------------------------------ 3
    show.step(f"3. The exchange: {len(ATTEMPTS)} callers, two doormen")

    body = exchange_body(token, first["rule"])
    show.say("""
        The workload posts its identity token and names a federation rule. The rule says which
        issuer, subject and audience it trusts, and which service account the caller then acts
        as. The answer is an access token that lives for minutes.
    """)
    show.data({**body, "assertion": token[:24] + "..."}, "POST /v1/oauth/token (real fields, made-up ids)")
    show.data(exchange(body, BASE, set())["body"], "response (simulated)")
    print()

    # THE NAIVE DOORMAN reads text that the holder may have written. Only the
    # signature ties it to a signer, and only the rule ties the signer to this job.
    strict = run_attempts()
    naive = {a["id"]: decode_only(token_for(a), BASE + a["at"]) for a in ATTEMPTS}
    show.table([[a["id"], a["story"], "lets in" if naive[a["id"]] else "refuses",
                 strict[a["id"]]["status"], strict[a["id"]]["reason"]
                 or f"token for {strict[a['id']]['body']['expires_in']} s"] for a in ATTEMPTS],
               ["id", "who is asking", "decode only", "all checks", "what the admin sees"])
    print()
    unwanted = [a["id"] for a in ATTEMPTS if a["id"] not in HONEST]
    show.value("should be refused", len(unwanted))
    show.value("decode only lets in", sum(naive[i] for i in unwanted))
    show.value("all checks let in", sum(strict[i]["status"] == 200 for i in unwanted))
    print()
    show.note("The caller never sees the last column. Every 401 carries the same documented message, "
              "\"Authentication failed\"; the reason is in the authentication history in the Claude "
              "Console. match_subject_prefix and jti_reused are documented names. The other reasons are "
              "this simulator's words.")

    # ------------------------------------------------------------------ 4
    show.step("4. Switch one check off: who walks in?")

    # The same test as for any layered defence (lesson 8.5): remove one layer at
    # a time and see what it alone was holding back. A row that says "nobody" is
    # not a useless check. A second check covers it, for THESE callers.
    meaning = {
        "algorithm": "the token chooses how it is checked",
        "issuer": "any provider may speak",
        "signature": "anyone may write the claims",
        "lifetime": "very long identity tokens count",
        "expiry": "old files keep working",
        "single use": "a copied token works again",
        "audience": "a token for another service works",
        "subject": "every workload there is trusted",
        "claims": "the second look at the repository owner is gone",
    }
    stories = {a["id"]: a["story"] for a in ATTEMPTS}
    rows = []
    for check, effect in meaning.items():
        result = run_attempts(frozenset({check}))
        inside = [i for i in unwanted if result[i]["status"] == 200]
        rows.append([check, effect, f"{inside[0]} {stories[inside[0]]}" if inside else "nobody: another check holds"])
        rows += [["", "", f"{i} {stories[i]}"] for i in inside[1:]]
    show.table(rows, ["check off", "what that means", "now gets a token"])
    print()
    show.say("""
        Read the table as three questions. Is the token genuine (algorithm, issuer, signature)?
        Is it fresh (lifetime, expiry, single use)? Is it meant for this (audience, subject,
        claims)? The first two groups stop strangers and thieves. The last group stops your own
        other workloads, and it is the one that YOU write.
    """)

    # ------------------------------------------------------------------ 5
    show.step("5. How wide is your rule? Run every possible caller against it")

    callers = TRUST["possible_callers"]
    show.say("""
        A genuine token is not yet the right caller: a CI service signs tokens for every
        repository it hosts. So test a rule as you would test any filter: list who could present
        a token, and count who gets in. One caller per issuer is intended.
    """)
    rows = []
    for candidate in TRUST["candidate_matches"]:
        rule = candidate["match"]
        if not (rule.get("subject_prefix") or rule.get("claims") or rule.get("condition")):
            rows.append([candidate["provider"], candidate["label"], "-", "-", "(refused when you create it)"])
            continue
        same = [c for c in callers if c["provider"] == candidate["provider"]]
        inside = [c for c in same if match_failure(rule, c["claims"]) is None]
        extra = [c["who"] for c in inside if not c["intended"]]
        rows.append([candidate["provider"], candidate["label"], f"{len(inside)} of {len(same)}", len(extra),
                     extra[0] if extra else "nobody"])
    show.table(rows, ["issuer", "the rule matches on", "let in", "unintended", "one of the unintended"])
    print()
    # "One repository" is still too wide for CI: a pull-request run executes code
    # that nobody has reviewed yet, and it would act as the service account.
    show.note("Claude's API refuses a match on the audience alone: it wants a subject, a claim or a condition too.")
    show.note("Always set the audience. The documentation describes a rule without one in two ways: the API "
              "reference applies a default, the Kubernetes guide warns that default-audience tokens match. "
              "This table assumes the worse reading.")

    # ------------------------------------------------------------------ 6
    show.step("6. Lifetimes: a refresh that still works at three in the morning")

    show.say("""
        The access token lives as long as the rule says, or twice what is left of the identity
        token if that is less, and at least 60 seconds. So a nearly dead identity cannot be
        turned into a long credential.
    """)
    show.table([[rule_s, left, minted_lifetime(rule_s, left)]
                for rule_s, left in ((600, 3595), (3600, 3595), (3600, 300), (3600, 20))],
               ["rule lifetime (s)", "identity left (s)", "access token lives (s)"])
    print()
    show.say("""
        The shortest lifetime looks safest. But an identity token that carries a jti can be
        exchanged only once, and the refresh reads the same file again. If the platform has not
        rewritten the file yet, the refresh presents a used token and is refused. Here is a
        service that sends one request every ten seconds for four hours, under five settings
        (simulated).
    """)
    settings = [
        ("rule 600 s, file lives 3600 s", {"rule_seconds": 600, "identity_ttl": 3600}),
        ("rule 3600 s, file lives 3600 s", {"rule_seconds": 3600, "identity_ttl": 3600}),
        ("rule 900 s, file lives 600 s", {"rule_seconds": 900, "identity_ttl": 600}),
        ("rule 600 s, new identity per exchange", {"rule_seconds": 600, "identity_ttl": 3600, "fresh": True}),
        ("rule 600 s, file 3600 s, check_jti off", {"rule_seconds": 600, "identity_ttl": 3600, "check_jti": False}),
    ]
    rows, span, gaps = [], 4 * 3600, []
    for label, options in settings:
        down = serve(**options)
        # A restart loses the cached access token, so the new process must
        # exchange again, perhaps with a file that was used a minute ago. Try a
        # restart at many moments and keep the worst.
        worst = max(serve(**options, restart_at=at) - down for at in range(60, 9000, 120))
        gaps.append(down / span)
        period = "each exchange" if options.get("fresh") else f"{rotation_period(options['identity_ttl'])} s"
        rows.append([label, period, f"{down / span:.0%}", f"up to {worst / 60:.0f} min" if worst else "nothing",
                     "refused" if options.get("check_jti", True) else "ACCEPTED"])
    show.table(rows, ["setting", "new identity every", "time without", "a restart adds", "copied token"])
    print()
    show.say(f"""
        The first row pairs a careful ten-minute access token with the usual one-hour file, and
        has no credential for {gaps[0]:.0%} of the time. The rule of thumb: the platform must write a new
        identity token more often than the client refreshes, and the client refreshes 120
        seconds before expiry. Best is a new identity token for each exchange, if the provider
        offers it. Next best is a file that is rewritten often. The row with 3600 and 3600 runs
        well until something restarts.
    """)
    show.note("The first row holds the sample values of the Kubernetes guide, and Kubernetes tokens carry a jti. This "
              "is a simulation of documented rules plus two assumptions: a new file appears one minute after "
              "its rotation is due, and the old access token still serves when an early refresh is denied. Let "
              "your own pod run for longer than one token lifetime and read the authentication history before "
              "you rely on any pairing.")
    show.note("check_jti off is the documented last resort. It removes the replay protection from every rule on that issuer.")

    # ------------------------------------------------------------------ 7
    show.step("7. Steal it: how long, how much, how far")

    drill = INVENTORY["leak_drill"]
    rng = random.Random(1505)
    thief = drill["attacker"]
    dollars = pricing.cost_usd("claude-opus-5-5", input_tokens=thief["input_tokens"],
                               output_tokens=thief["output_tokens"])
    shares = [p["share"] for p in drill["detection_paths"]]
    response = []                          # hours from the theft until someone has switched the credential off
    for _ in range(4000):
        path = rng.choices(drill["detection_paths"], weights=shares)[0]
        response.append(rng.uniform(*path["hours"]) + rng.uniform(*drill["rotation_hours"]))

    show.say(f"""
        4,000 simulated thefts. How a leak gets noticed is made up: a scanner
        ({shares[0]:.0%} of cases), a usage alert ({shares[1]:.0%}), the invoice ({shares[2]:.0%}), or nobody until the
        next rotation ({shares[3]:.0%}). The switch-off then takes {drill['rotation_hours'][0]} to {drill['rotation_hours'][1]} hours. The thief sends
        {thief['requests_per_minute']} requests a minute at a list price of ${dollars:.3f} each.
    """)
    # A credential with an expiry is stolen at a random moment of its life, so
    # what is left is uniform between zero and the full lifetime. The thief stops
    # at whichever comes first: the expiry or your response.
    lives = [("static key, no expiry", None), ("static key, 30-day expiry", 720), ("access token, 24 h", 24),
             ("access token, 1 h", 1), ("access token, 10 min", 1 / 6)]
    rows, middle = [], {}
    for label, life in lives:
        exposed = [r if life is None else min(r, rng.uniform(0, life)) for r in response]
        middle[label], p95 = median(exposed), quantiles(exposed, n=20)[-1]
        ended = sum(1 for r, e in zip(response, exposed) if e < r) / len(response)
        sent = middle[label] * thief["requests_per_minute"] * 60
        rows.append([label, hours_text(middle[label]), hours_text(p95), f"{sent:,.0f}",
                     f"${sent * dollars:,.0f}", f"{ended:.0%}"])
    show.table(rows, ["stolen credential", "median use", "95th pct", "median requests", "median cost", "expiry came first"])
    print()
    ratio = middle["static key, no expiry"] / middle["access token, 10 min"]
    show.value("static against 10 min", f"{ratio:,.0f} times longer in the median case")
    print()
    show.note("The last column is the point. With a short life, the loss no longer depends on how fast you "
              "notice. The dollar figures ignore rate limits and spend limits.")
    show.note("A monthly spend limit on a workspace (lesson 8.7) caps that workspace only, not the others that an "
              "organisation-wide key can reach. On the default workspace it might not count Managed Agents "
              "sessions. So set the organisation's spend limit too.")
    show.note("Archiving the rule stops new exchanges at once, but a token that was already minted stays valid "
              "until it expires. So the lifetime in the rule is your worst case after that switch-off.")
    print()

    # REACH is the second half of the blast radius. The scope in the rule is a
    # ceiling on what the token can call. Both workspace scopes are documented;
    # the actions are ordinary requests that a thief might try. A key carries the
    # role of its owner, so the first column assumes the worst owner: an admin.
    model, resources, elsewhere, admin = "model calls", "resources", "other workspace", "admin"
    reach = [{model, resources, elsewhere, admin}, {model, resources}, {model, resources}, {model}]
    actions = [("run up model requests", model), ("download files that skills or code execution made", resources),
               ("start an agent session that uses a stored vault", resources), ("change a skill", resources),
               ("do the same in the payroll workspace", elsewhere), ("invite a new developer to the organisation", admin)]
    show.table([[what] + ["yes" if need in allowed else "no" for allowed in reach] for what, need in actions]
               + [["open to the thief"] + [f"{sum(need in allowed for _, need in actions)} of {len(actions)}"
                                           for allowed in reach]],
               ["a thief tries to", "key, whole org (admin)", "key, 1 workspace", "workspace:developer", "workspace:inference"])
    print()
    show.note("The last two columns are scopes of a federated token. The default, workspace:developer, opens as "
              "much as a workspace key. A job that only calls Messages should get workspace:inference. An "
              "organisation-wide key works in every workspace where its owner's role allows API use. If the owner "
              "is an admin, as in the first column, it also opens the Admin API: members, invites, workspaces, "
              "API keys. A key for one workspace does not.")
    show.say(f"""
        One thief is not in the tables: the one who runs code INSIDE the reorder pod. The
        platform keeps signing identities for that pod, so this thief keeps getting tokens until
        you find and remove the code. That takes the detection time again (median {hours_text(middle['static key, no expiry'])} here).
        Federation protects against a copied secret. Against a captured workload you need the
        sandbox and network limits of lesson 8.5, a narrow scope and a spend limit.
    """)

    # ------------------------------------------------------------------ 8
    show.step("8. The secrets you must still store: the model orders parts without seeing one")

    store = SecretStore(INVENTORY["still_stored"])
    show.say("""
        The parts supplier knows nothing about federation. Its token has to be stored somewhere.
        What you can control: one copy, a named list of readers, an age limit, a line in a log
        for each read.
    """)
    for attempt in INVENTORY["read_attempts"]:
        try:
            store.read(attempt["caller"], attempt["secret"])
        except PermissionError:
            pass                           # the store has recorded it; the table below shows it
    show.table([[e["caller"], e["secret"], "read" if e["allowed"] else "DENIED"] for e in store.log],
               ["caller", "secret", "result"])
    print()
    for entry in store.overdue():
        show.value("overdue for rotation", f"{entry['name']}: {entry['age_days']} days old, limit {entry['rotate_days']}")
    print()

    # THE MODEL'S CONTEXT IS NOT A STORE. Whatever is in a prompt can come back
    # out in a reply, is sent again on every turn, and lands in transcripts and
    # traces. So the model asks for the ACTION, and the tool handler (your code,
    # outside the model) adds the credential.
    raw_answers: list[str] = []

    def order_parts(part: str = "", quantity: int = 0, **_) -> str:
        if not part or int(quantity) <= 0:
            raise ValueError("Give a part number and a quantity above zero.")
        secret = store.read("order_parts tool handler", "NORTHGATE_API_TOKEN")
        answer = supplier_api({"host": "api.northgate-parts.example", "json": {"part": part, "quantity": int(quantity)},
                               "headers": {"Authorization": f"Bearer {secret}"}})
        raw_answers.append(answer)
        # The way BACK matters too: passing an echoed header on would hand the token to the model.
        return store.scrub(answer)

    system = ("You place part orders for the workshop Spoke & Sprocket. Use the order_parts tool, then "
              "tell the user the order number and the delivery day in one sentence.")
    task = "We are nearly out of brake pads. Please order 12 of part BP-210."
    run = run_agent(task, tools=[ORDER_TOOL], handlers={"order_parts": order_parts}, system=system,
                    max_turns=4, max_tokens=600, trace=False, offline=Script([
                        tool_call("order_parts", part="BP-210", quantity=12),
                        "Ordered 12 brake pads (BP-210): order NG-7731, arriving Thursday."]))
    if not raw_answers:
        # A small local model may skip the tool. The comparison below needs an answer.
        show.note("The model placed no valid order, so the lesson places the same order itself.")
        order_parts(part="BP-210", quantity=12)
    show.value("the model asked for", json.dumps(run.tool_calls[0]["input"]) if run.tool_calls else "(no tool call)")
    if run.tool_calls:
        show.value("the model received", "")
        show.block({"type": "text", "text": run.tool_calls[0]["result"]})
    show.value("the model answered", run.final_text.strip() or "(no text)")
    print()

    # Compare with the design that people build first: the token in the system
    # prompt "so the model can use it", and the supplier's answer passed on raw.
    secret = store.entries["NORTHGATE_API_TOKEN"]["fake_value"]
    ours = {"system prompt": system, "conversation": json.dumps(run.messages)}
    first_idea = {"system prompt": f"{system} Sign in with the token {secret}.",
                  "conversation": json.dumps(run.messages) + raw_answers[0]}
    # The system prompt travels with EVERY request of the run, so it counts once per turn.
    for design in (ours, first_idea):
        design["requests of this run"] = design["system prompt"] * run.turns + design["conversation"]
    show.table([[place, first_idea[place].count(secret), ours[place].count(secret)] for place in ours],
               ["copies of the value in", "token in the prompt", "token in the handler"])
    print()
    show.note("Search your own transcripts and traces for the known values of your stored secrets. The right "
              "count is zero. Lesson 11.2 covers what a trace may record at all.")

    # ------------------------------------------------------------------ 9
    show.step("9. When the agent runs its own code: a vault that swaps at the exit")

    show.say("""
        Step 8 works when the tool is your code. An agent with a shell runs programs that expect
        the token in an environment variable. Claude Managed Agents can keep such a secret in a
        vault: the sandbox holds a placeholder, and the real value replaces it outside the
        sandbox, only for the hosts and the request parts you allow. This works in Anthropic's
        cloud sandboxes. Self-hosted sandboxes do not support this kind of credential yet; there
        you run your own proxy that makes the swap (lesson 8.6 builds a proxy that holds a key).
    """)
    credential = {
        "display_name": "Northgate ordering token",
        "auth": {"type": "environment_variable", "secret_name": "NORTHGATE_API_TOKEN",
                 "secret_value": "<read from your secret store>",
                 "networking": {"type": "limited", "allowed_hosts": ["api.northgate-parts.example"]},
                 "injection_location": {"header": True, "body": False}},
    }
    show.data(credential, "POST /v1/vaults/{vault_id}/credentials (shown, not sent; "
                          "anthropic-beta: managed-agents-2026-04-01)")
    print()
    environment_hosts = ["api.northgate-parts.example", "files.example"]
    trips = [("order call, token in a header", "api.northgate-parts.example", "header"),
             ("the same call, token in the body", "api.northgate-parts.example", "body"),
             ("tricked script posts it to another open host", "files.example", "header"),
             ("the script tries a host nobody allowed", "collector.attacker.example", "header")]
    show.table([[what, vault_egress({"host": host, "where": where}, credential, environment_hosts)]
                for what, host, where in trips], ["request from the sandbox (simulated)", "what leaves"])
    print()
    show.note("Two lists must both contain the host: the credential's (who may receive the secret) and the "
              "environment's (what the sandbox may reach). Leave injection_location out on create and both "
              "the header and the body are enabled, so name both fields.")
    show.note("The placeholder protects the value, not its use: code in the sandbox can still order parts. And "
              "answers come back unfiltered, so a host that echoes headers undoes the protection. Give the "
              "agent no Claude API key or access token at all, not even through a vault.")

    # ------------------------------------------------------------------ 10
    show.step("10. The real settings, and the old key that silently wins")

    reorder = RULES["fdrl_FAKE_reorder"]
    issuer = ISSUERS[reorder["issuer_id"]]
    show.data({"name": "workshop-cluster", "issuer_url": issuer["issuer_url"], "jwks": {"type": "discovery"},
               "check_jti": issuer["check_jti"], "max_jwt_lifetime_seconds": issuer["max_jwt_lifetime_seconds"]},
              "POST /v1/organizations/federation_issuers (shown, not sent)")
    # A lifetime that step 6 found workable, with an identity file of 600 seconds.
    reorder = {**reorder, "token_lifetime_seconds": 900}
    show.data({k: v for k, v in reorder.items() if k != "id"},
              "POST /v1/organizations/federation_rules (shown, not sent)")
    print()
    show.note("Both requests need an OAuth token with the org:admin scope (`ant auth login --scope org:admin`). An "
              "Admin API key is not accepted here. The Connect workload wizard in the Claude Console creates the "
              "same resources.")
    show.note(f"This rule lives 900 s, not the 600 s of step 3. It needs an identity file that is rewritten "
              f"often: expirationSeconds: 600 in the pod's token volume, as in row 3 of step 6. With the usual 3600 s file, "
              f"the same simulation has no credential for {serve(900, 3600) / span:.0%} of the time.")
    print()
    federation = {
        "ANTHROPIC_FEDERATION_RULE_ID": reorder["id"], "ANTHROPIC_ORGANIZATION_ID": TRUST["organization_id"],
        "ANTHROPIC_SERVICE_ACCOUNT_ID": reorder["target"]["service_account_id"],
        "ANTHROPIC_WORKSPACE_ID": reorder["workspace_id"],
        "ANTHROPIC_IDENTITY_TOKEN_FILE": "/var/run/secrets/anthropic.com/token",
    }
    show.data(federation, "environment of the job: five settings and not one secret")
    print()
    show.say("""
        With these set, the code is `client = Anthropic()`. The SDK does the exchange and the
        refresh. But the SDK looks for credentials in a fixed order, and an API key comes before
        federation. Five containers of the workshop, as found during the move (made up):
    """)
    containers = [
        ("reorder job, key removed", federation),
        ("CI runner, old key still set", {**federation, "ANTHROPIC_API_KEY": key["fake_value"]}),
        ("report job, key set to an empty string", {**federation, "ANTHROPIC_API_KEY": ""}),
        ("staging, with a profile", {**federation, "ANTHROPIC_PROFILE": "staging"}),
        ("new job, rule id forgotten", {k: v for k, v in federation.items() if "RULE" not in k}),
    ]
    results = [(name, resolve(env)) for name, env in containers]
    show.table(results, ["container", "what the SDK uses (tier and source)"])
    print()
    on_key = sum(1 for _, r in results if r.startswith("2"))
    show.value("variables in charge", f"{sum(1 for _, r in results if r.startswith('4'))} of {len(results)} containers")
    show.value("key variable in the way", f"{on_key} of {len(results)} containers")
    print()
    show.note("Move in this order: set up federation next to the key, unset the key everywhere (unset, not "
              "blank), confirm the source with `ant auth status`, then delete the key. Until it is "
              "deleted, every copy of step 1 still works.")

    # ------------------------------------------------------------------ 11
    show.step("11. Choose by where the code runs, then measure")

    # ONE QUESTION decides: can the platform sign a statement about this
    # workload? If it can, store nothing. If it cannot, store one narrow key
    # with an expiry. Claude behind a cloud platform's own endpoint takes that
    # platform's credentials: the same idea with a different token service.
    places = [
        ("nightly reorder job on Kubernetes", "identity provider"), ("prompt tests in GitHub Actions", "identity provider"),
        ("a developer trying a prompt", "laptop"), ("the label printer's mini PC", "nothing"),
        ("warranty pilot on Amazon Bedrock", "AWS"), ("parts search on Google Cloud", "Google Cloud"),
        ("invoice pilot on Microsoft Foundry", "Azure"),
    ]
    choices = [(name, *CREDENTIAL_FOR[where]) for name, where in places]
    show.table([[name, use, "YES" if stored else "no"] for name, use, stored in choices],
               ["workload", "credential", "API key stored?"])
    print()
    show.note("`ant auth login` creates no API key, but it keeps a refresh token (it fetches new access tokens) in "
              "the profile's credentials file. Treat that file as a secret, and run `ant auth logout` on a "
              "machine you give up.")
    show.value("static keys left", f"{sum(stored for *_, stored in choices)}, for {len(choices)} workloads")
    print()
    reasons: dict = {}
    for result in strict.values():
        if result["status"] == 401:
            reasons[result["reason"]] = reasons.get(result["reason"], 0) + 1
    show.say("Five numbers to watch in your own system, with the workshop's made-up values:")
    show.table([
        ["containers where a static key wins", "0", f"{on_key} of {len(results)}"],
        ["age of the oldest static key", "under your limit", f"{key['created_days_ago']} days"],
        ["longest access-token lifetime in a rule", "minutes", f"{max(r['token_lifetime_seconds'] for r in (reorder, RULES['fdrl_FAKE_ci_main']))} s"],
        ["denied exchanges, by reason", "steady, and explained", f"{sum(reasons.values())}, {len(reasons)} different reasons"],
        ["stored secrets past their rotation age", "0", f"{len(store.overdue())} of {len(store.entries)}"],
    ], ["measure", "want", "now"])
    print()
    show.note("Look at each jti_reused. Usually it is a retry loop or a file that was not rewritten (step 6). But a "
              "thief who uses a copied identity token FIRST leaves the same line, under your honest job's name.")

    show.takeaways([
        "A static key is as dangerous as its worst copy, for as long as it takes you to notice. A short-lived "
        "token replaces both with one number that you set.",
        "Federation trusts a signed statement that is genuine (issuer, signature), fresh (expiry, single use) and "
        "meant for this (audience, subject). Decoding a token checks none of that.",
        "Write the rule for one workload: exact subject, always an audience, the narrowest scope. Then run every "
        "possible caller against it and count who else gets in.",
        "Match the lifetimes. The platform must produce a new identity token before each refresh, or a "
        "single-use identity turns a short lifetime into an outage.",
        "Store what is left in one place with readers, ages and a log. Let the tool handler add it, or a "
        "vault that swaps it in on the way out of the sandbox, and scrub what comes back. The model never "
        "needs the value.",
        "The move is finished when the old key is unset everywhere and deleted. Before that, it still wins.",
    ])

    # TRY THIS
    # --------
    # 1. In data/05_federation_rules.json, change the reorder rule's
    #    subject_prefix to "system:serviceaccount:*". Which attempt of step 3 now
    #    gets a token, and why does it appear in every row of step 4 as well?
    # 2. In step 6, add a setting with rule_seconds=1800 and identity_ttl=1800,
    #    then one with 1200 and 1800. Can you predict which one has a gap before
    #    you run it? (Compare rotation_period() with the lifetime minus 120.)
    # 3. In data/05_secret_inventory.json, give the scanner path a share of 0.95
    #    and the other three 0.05 in total. The static key's median falls a lot.
    #    What happens to the 95th percentile of the one-hour token?
    # 4. In supplier_api(), send the headers back as base64 text instead of plain
    #    JSON. The scrub in step 8 misses the token and the count still says zero.
    #    What would you change: the scrub, the search, or which fields of the
    #    supplier's answer reach the model at all?


if __name__ == "__main__":
    run_lesson(main)
