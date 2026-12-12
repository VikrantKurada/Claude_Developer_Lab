"""
Lesson 2.4: Images, documents, the Files API and paying for a prefix once

WHAT YOU WILL LEARN
-------------------
* The content blocks that carry an image or a document, and the three ways a
  block can point at the bytes: base64, url, or an uploaded file.
* How to work out what an image costs BEFORE you send it (28-pixel patches,
  two resolution tiers).
* The Files API life cycle - upload once, reference by `file_id`, delete - and
  how the file's MIME type decides which block it belongs in.
* The ingestion failures you will meet, their status codes, and the one
  failure that returns no error at all.
* Prompt caching as a PREFIX match over tools, then system, then messages:
  how to lay out a request that carries a long document so the document is
  paid for once, how to prove it from `usage`, and what silently breaks it.

WHY IT MATTERS
--------------
Real products receive photos, PDFs, spreadsheets and exports, not tidy text.
Each one has to be put in the right kind of block or the request is rejected.
Images are billed by their pixel size, so a careless upload path can multiply
the bill without improving a single answer. Uploaded files are visible to the
whole workspace, so a careless handler can show one customer another
customer's document. And a long document that every request starts with can be
paid for once and then re-read at a small fraction of the price, but only if
nothing in front of it changes. A broken cache raises no error: the bill is
simply higher.

HOW TO RUN
----------
    python run.py 2.4                    your local model reads a picture and a document
    python run.py 2.4 --offline          scripted replies; everything else is identical
    python run.py 2.4 --provider claude  real uploads and real cache meters (optional
                                         setup; by our estimate a few cents at list prices)

WORDS USED
----------
content block  One piece of a message's content: {"type": "text", ...},
               {"type": "image", ...} and so on (lesson 2.1).
base64         A way of writing any bytes (a picture, a PDF) as plain letters and
               digits, so they can travel inside a JSON request. The text is about
               a third bigger than the original file.
MIME type      A standard label for a kind of file: "image/png", "application/pdf".
visual token   What an image is billed in: one token per 28 x 28 pixel patch.
file_id        The id the Files API returns for an uploaded file ("file_...").
workspace      A compartment inside an Anthropic organisation, with its own API
               keys, files and caches. It is the isolation boundary for files.
prefix         The start of a request, up to some point. Caching works on prefixes.
breakpoint     A `cache_control` marker: "remember everything up to here".
TTL            Time to live: how long a cache entry lasts (5 minutes or 1 hour).
"""

import base64
import copy
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (chat, claude_client, claude_request, current_provider,  # noqa: E402
                 estimate_tokens, get_settings, pricing, run_lesson, show)

DATA = Path(__file__).resolve().parent / "data"
RECEIPT = DATA / "04_receipt.png"            # a 560 x 392 pixel picture of a workshop receipt
REFUND_PDF = DATA / "04_refund_policy.pdf"   # a one-page PDF
HANDBOOK = (DATA / "04_shop_policy.txt").read_text(encoding="utf-8")   # long, stable text
INBOX = json.loads((DATA / "04_inbox.json").read_text(encoding="utf-8"))["files"]
PRICED_MODEL = "claude-opus-5-5"             # the model whose list prices the arithmetic uses


# ---------------------------------------------------------------------------
# PART A helpers: what an image costs
# ---------------------------------------------------------------------------
# Claude does not bill an image by its file size. It cuts the picture into
# square PATCHES of 28 x 28 pixels and charges one "visual token" per patch:
#
#     visual tokens = ceil(width / 28) * ceil(height / 28)
#
# Each model also has a largest picture it looks at, given as TWO limits: a
# longest edge in pixels and a maximum number of visual tokens. A picture over
# either limit is shrunk first (same shape, fewer pixels), so the cost is capped.
# The high-resolution tier applies to Claude 4.7 and later models, the standard
# tier to the others. (Numbers from the vision documentation; check it for your model.)
PATCH = 28
TIERS = {"standard": (1568, 1568), "high-resolution": (2576, 4784)}   # (longest edge, max tokens)


def patch_count(width: int, height: int) -> int:
    """How many 28 x 28 patches cover the picture (a part-filled patch counts whole)."""
    return math.ceil(width / PATCH) * math.ceil(height / PATCH)


def size_after_downscaling(width: int, height: int, tier: str) -> tuple[int, int]:
    """The size the API shrinks a picture to: the LARGEST size with the same shape
    that satisfies both limits. Follows the reference code in the documentation
    ("How Claude resizes and pads images"); unchanged if the picture already fits."""
    max_edge, max_tokens = TIERS[tier]

    def fits(w: int, h: int) -> bool:
        # Each edge is measured after rounding it up to whole patches, the way
        # the picture is padded before it is cut into patches.
        edges_ok = math.ceil(w / PATCH) * PATCH <= max_edge and math.ceil(h / PATCH) * PATCH <= max_edge
        return edges_ok and patch_count(w, h) <= max_tokens

    if fits(width, height):
        return width, height
    if height > width:                       # portrait: solve it lying down, turn it back
        new_height, new_width = size_after_downscaling(height, width, tier)
        return new_width, new_height
    # Find the longest edge that still fits by halving the range each time (a
    # "binary search"): try the middle; if it fits, the answer is that or larger,
    # otherwise it is smaller. A 4K picture needs 12 tries instead of thousands.
    shape = width / height
    fitting, too_big = 1, width              # 1 pixel always fits; the full width does not
    while fitting + 1 < too_big:
        middle = (fitting + too_big) // 2
        if fits(middle, max(round(middle / shape), 1)):
            fitting = middle
        else:
            too_big = middle
    return fitting, max(round(fitting / shape), 1)


def visual_tokens(width: int, height: int, tier: str) -> int:
    """What a picture is billed: the patches of the size the model actually sees."""
    return patch_count(*size_after_downscaling(width, height, tier))


def png_size(data: bytes) -> tuple[int, int]:
    """Width and height of a PNG, read from its header without decoding the picture.
    A PNG starts with an 8-byte signature and a header chunk; bytes 16 to 23 hold
    the width and the height as two 4-byte big-endian integers."""
    return struct.unpack(">II", data[16:24])


# ---------------------------------------------------------------------------
# PART B helpers: which block does a file go in, and a pretend Files service
# ---------------------------------------------------------------------------
# The Files API stores each file with a MIME type, and the MIME type decides the
# content block. This table is the documented mapping; every other type (a
# dataset, for example) goes in a `container_upload` block for code execution.
BLOCK_FOR_MIME = {
    "application/pdf": "document", "text/plain": "document",
    "image/jpeg": "image", "image/png": "image", "image/gif": "image", "image/webp": "image",
}
# What our application does with each file extension: (MIME type to upload with,
# where it goes, why). It is a plain table on purpose. Python's `mimetypes` module
# guesses differently from machine to machine; an ingestion path must not.
ROUTES = {
    ".pdf": ("application/pdf", "document", "text and page images are read"),
    ".txt": ("text/plain", "document", "plain text"),
    ".png": ("image/png", "image", "a supported image format"),
    ".jpg": ("image/jpeg", "image", "a supported image format"),
    ".jpeg": ("image/jpeg", "image", "a supported image format"),
    ".gif": ("image/gif", "image", "a supported image format"),
    ".webp": ("image/webp", "image", "a supported image format"),
    # .csv and .md are already text. Upload them as text/plain to have them READ;
    # send a .csv to code execution instead when Claude must COMPUTE over it.
    ".csv": ("text/plain", "document", "already text: upload as text/plain"),
    ".md": ("text/plain", "document", "already text: upload as text/plain"),
    ".docx": (None, "convert first", "not a document type: extract the text"),
    ".xlsx": (None, "convert first", "not a document type: export as text"),
    ".parquet": ("application/octet-stream", "container_upload", "data to compute on: code execution"),
    ".zip": (None, "unpack first", "an archive: route each file inside it"),
}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024         # the Files API limit for one file ("500 MB" in the docs)


def route(filename: str, size_bytes: int) -> tuple:
    """Decide what to do with one incoming file. No model is involved: this is
    ordinary code, so it can be unit-tested and it never surprises you."""
    if size_bytes > MAX_UPLOAD_BYTES:
        return (None, "reject", "over the 500 MB limit for one file")
    unknown = (None, "stop", "no rule for this type: do not guess")
    return ROUTES.get(Path(filename).suffix.lower(), unknown)


def block_for(file_id: str, mime_type: str) -> dict:
    """The content block for an uploaded file. `mime_type` is the type OUR code
    uploaded the file with and wrote down at that moment (see `registry` in step
    5), never what a caller claims the file is."""
    kind = BLOCK_FOR_MIME.get(mime_type, "container_upload")
    if kind == "container_upload":
        # For the code execution tool's sandbox. Note the different shape:
        # `file_id` sits at the top level, with no `source`.
        return {"type": "container_upload", "file_id": file_id}
    return {"type": kind, "source": {"type": "file", "file_id": file_id}}


class FakeApiError(Exception):
    """An HTTP error from the pretend Files service below: a status code and a message."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# The pretend service is a dict {file_id: metadata} and three functions. The
# metadata fields and the STATUS CODES are the documented ones; the error wording
# is this lesson's own. It exists so the failures in step 6 can be shown for free.
def fake_upload(service: dict, filename: str, mime_type: str, size_bytes: int) -> dict:
    if size_bytes > MAX_UPLOAD_BYTES:
        raise FakeApiError(413, "the file exceeds the 500 MB limit")
    file_id = f"file_lab_{len(service) + 1:03d}"
    service[file_id] = {
        "id": file_id, "type": "file", "filename": filename, "mime_type": mime_type,
        "size_bytes": size_bytes, "created_at": "2026-01-01T00:00:00Z",
        "downloadable": False,   # False for everything YOU upload
        "expires_at": None,      # None = kept until you delete it
    }
    return service[file_id]


def fake_reference(service: dict, block: dict) -> None:
    """What the Messages API checks when a block in a request names a file_id."""
    file_id = block.get("file_id") or block["source"]["file_id"]
    if file_id not in service:
        raise FakeApiError(404, f"file {file_id} not found")
    stored = service[file_id]["mime_type"]
    if block["type"] != BLOCK_FOR_MIME.get(stored, "container_upload"):
        raise FakeApiError(400, f"file type {stored} does not match block type '{block['type']}'")


def fake_download(service: dict, file_id: str) -> None:
    if not service[file_id]["downloadable"]:
        raise FakeApiError(400, "not downloadable: only files Claude created can be downloaded")


def attempt(function, *arguments) -> str:
    """Run one call against the pretend service and describe how it ended."""
    try:
        function(*arguments)
        return "200 accepted"
    except FakeApiError as error:
        return f"{error.status} {error}"


def upload(service: dict, path: Path, filename: str, mime_type: str) -> dict:
    """Upload one file and return its metadata as a plain dict: a real upload on
    the claude back end, the pretend service everywhere else."""
    if current_provider() == "claude":
        with open(path, "rb") as handle:
            # The SDK takes (file name, open binary file, MIME type). The Files API
            # is generally available: `client.files`, no beta header. Add
            # `expires_in_seconds=...` (1 hour to 90 days) for a file that should
            # remove itself; without it a file stays until you delete it.
            uploaded = claude_client().files.upload(file=(filename, handle, mime_type))
            return uploaded.to_dict(mode="json")     # the SDK object as a plain dict
    return fake_upload(service, filename, mime_type, path.stat().st_size)


def delete_uploads(files: list) -> None:
    """Delete real uploads (claude back end only). One failed delete must not
    hide the others, so each is tried on its own."""
    for file in files:
        try:
            claude_client().files.delete(file["id"])
            show.note(f"Deleted {file['id']} with client.files.delete(file_id).")
        except Exception as error:   # noqa: BLE001 - report it and go on to the next file
            show.note(f"Could not delete {file['id']} ({type(error).__name__}); delete it by hand.")


# ---------------------------------------------------------------------------
# PART C helpers: a request laid out for caching, and a cache you can watch
# ---------------------------------------------------------------------------
TOOLS = [
    {"name": "lookup_work_order", "description": "Fetch one work order by its WO- number.",
     "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}},
                      "required": ["order_id"], "additionalProperties": False}},
    {"name": "search_parts", "description": "Search the parts stock by keyword.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                      "required": ["query"], "additionalProperties": False}},
]
OPENING = ("You are the Spoke & Sprocket service desk assistant. Answer from the handbook document "
           "in one or two sentences. Use a tool only for a work order number or a stock question.")


def desk_request(question: str, *, tools=TOOLS, opening=OPENING, handbook=HANDBOOK,
                 question_first: bool = False) -> dict:
    """One service desk request, as the exact arguments the Claude API would get.

    The handbook travels as a `document` block. A document block takes the
    image block's three kinds of source (base64 and url, both for a PDF, and
    file) plus two of its own: inline plain text, and a list of content blocks.
    The inline text form is used here: {"type": "text", "media_type":
    "text/plain", "data": ...}. It needs no upload, and the lab's Ollama
    adapter can paste it into the prompt, so a local model can read it too.

    `cache_control: {"type": "ephemeral"}` on the block is a BREAKPOINT. It asks
    the API to store everything up to and including this block, and to reuse
    the stored copy when a later request starts with exactly the same bytes.
    Add `"ttl": "1h"` for a one-hour entry; the default lives 5 minutes. The
    marker goes on a message content block (text, image, document, tool use,
    tool result), a system text block or a tool definition; a request may
    carry at most 4."""
    document = {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": handbook},
        "title": "Service desk handbook",
        "cache_control": {"type": "ephemeral"},
    }
    ask = {"type": "text", "text": question}
    # STABLE FIRST: the document, then the question that changes. (`question_first`
    # exists only so step 8 can show what the wrong order costs.)
    content = [ask, document] if question_first else [document, ask]
    return claude_request([{"role": "user", "content": content}],
                          system=opening, tools=tools, max_tokens=400)


def rendered(request: dict) -> list:
    """The request as one ordered list of pieces, in the order the API lays it out
    for caching: every tool, then the system prompt, then every content block of
    every message. A prefix is "the first N pieces of this list"."""
    pieces = list(request.get("tools") or [])
    system = request.get("system") or []
    pieces += [{"type": "text", "text": system}] if isinstance(system, str) else system
    for message in request["messages"]:
        content = message["content"]
        pieces += [{"type": "text", "text": content}] if isinstance(content, str) else content
    return pieces


def simulate_cache(cache: dict, now: int, request: dict, minimum: int = 512, ttl: int = 300) -> dict:
    """A toy prompt cache for a request with ONE breakpoint. Returns the three
    `usage` fields the real API reports. Token counts are estimates.

    The cache key is the exact text from the very start of the request up to the
    marked block. One changed character anywhere in that stretch is a different
    key, so nothing stored under the old key is found."""
    # `cache` maps each key to the second at which that entry expires; `now` is
    # the current second of the simulation.
    pieces = rendered(request)
    marked = [index for index, piece in enumerate(pieces) if "cache_control" in piece]
    cut = marked[-1] + 1 if marked else 0        # pieces before `cut` form the prefix
    prefix = json.dumps(pieces[:cut])
    prefix_tokens = estimate_tokens(prefix)
    key = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
    rest = pieces[cut:]                          # what follows the breakpoint: never cached
    usage = {"input_tokens": estimate_tokens(json.dumps(rest)) if rest else 0,
             "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    if not marked or prefix_tokens < minimum:
        # Below the model's minimum cacheable length nothing is stored. There is
        # no error and no warning: the marker is simply ignored.
        usage["input_tokens"] += prefix_tokens
    elif cache.get(key, -1) > now:
        usage["cache_read_input_tokens"] = prefix_tokens     # a hit: cheap
        cache[key] = now + ttl                               # a read restarts the timer
    else:
        usage["cache_creation_input_tokens"] = prefix_tokens  # a write: costs extra
        cache[key] = now + ttl
    return usage


def local_model_sees_images() -> bool:
    """True when the configured Ollama model reports the "vision" capability.
    (Ollama lists what each installed model can do; the lab's adapter asks it.)"""
    from lab.providers import ollama
    settings = get_settings()
    return "vision" in ollama.capabilities(settings, ollama.pick_model(settings, need_tools=False))


def shorten(text: str, keep: int = 48) -> str:
    """Shorten long text for display only (never for sending)."""
    return text if len(text) <= keep else f"{text[:keep]}... ({len(text):,} characters)"


def main() -> None:
    show.title("Lesson 2.4: Images, documents, the Files API and paying for a prefix once")
    on_claude = current_provider() == "claude"

    # ------------------------------------------------------------------ 1 --
    show.step("1. An image is a content block; three ways to point at its bytes")
    # In lesson 2.1 message content was a list of blocks. A picture is one more
    # block type, {"type": "image", "source": {...}}, and `source` says where the
    # bytes are. There are exactly three kinds of source:
    png_bytes = RECEIPT.read_bytes()
    as_base64 = {"type": "image", "source": {
        "type": "base64",                 # the bytes travel INSIDE the request, as text
        "media_type": "image/png",        # JPEG, PNG, GIF and WebP are the supported formats
        "data": base64.standard_b64encode(png_bytes).decode("ascii")}}
    as_url = {"type": "image", "source": {
        "type": "url",                    # the API fetches the picture itself
        "url": "https://files.example.com/receipts/WO-2210.png"}}
    as_file = {"type": "image", "source": {
        "type": "file",                   # uploaded earlier through the Files API (step 5)
        "file_id": "file_EXAMPLE"}}
    # Which one? base64 works everywhere, including a local model, but the whole
    # picture is re-sent on EVERY turn of a conversation (the API is stateless).
    # A url is small, but the picture must be reachable from the internet, and if
    # the address later serves different bytes, an earlier turn has changed under
    # you (which can invalidate the thinking blocks of later turns; lesson 2.2).
    # A file_id is small AND its bytes are fixed, so prefer it for anything used
    # more than once. Amazon Bedrock and the Google-managed Claude models on
    # Google Cloud accept base64 only.
    display = {"type": "image", "source": dict(as_base64["source"])}
    display["source"]["data"] = shorten(as_base64["source"]["data"], 24)
    show.data(display, "base64 source")
    show.data(as_url, "url source")
    show.data(as_file, "file source")

    # ------------------------------------------------------------------ 2 --
    show.step("2. What an image costs: one token per 28 x 28 pixel patch")
    width, height = png_size(png_bytes)
    sizes = [("small icon", 200, 200), ("square photo", 1000, 1000),
             ("full HD screenshot", 1920, 1080), ("4K screenshot", 3840, 2160),
             ("our receipt", width, height)]
    rows = []
    for name, w, h in sizes:
        row = [name, f"{w}x{h}"]
        for tier in TIERS:
            new_w, new_h = size_after_downscaling(w, h, tier)
            row.append("as is" if (new_w, new_h) == (w, h) else f"{new_w}x{new_h}")
            row.append(f"{visual_tokens(w, h, tier):,}")
        rows.append(row)
    show.table(rows, ["image", "pixels", "standard: seen as", "tokens", "high-res: seen as", "tokens"])
    # The first four rows match the table in the vision documentation. The product
    # consequence: you pay for pixels, not for information. A 4K screenshot of
    # three words costs as much as a 4K page of small print. And on the standard
    # tier a full HD screenshot is shrunk anyway, so sending it full size bought
    # nothing. Resize to what the task needs BEFORE sending.
    # (Shrinking is silent. When your code depends on exact pixel positions, add
    # "transformations": {"oversized_image": "error"} to the image block: the API
    # then rejects an oversized picture with a 400 instead of shrinking it.)
    price = pricing.MODELS[PRICED_MODEL].input          # dollars per million input tokens
    full = 300 * visual_tokens(1920, 1080, "high-resolution")
    smaller = 300 * visual_tokens(1280, 720, "high-resolution")
    show.say(f"""
        A job of 300 full HD screenshots on {PRICED_MODEL} (high-resolution tier, ${price:.2f}
        per million input tokens, {pricing.PRICE_SNAPSHOT} list price): {full:,} tokens =
        ${full * price / 1e6:.2f}. Shrunk to 1280x720 first: {smaller:,} tokens =
        ${smaller * price / 1e6:.2f}. Text you still need to read sets how far you can shrink.
    """)
    # Other limits worth knowing (first-party Claude API): up to 600 images per
    # request (100 on models with a 200k-token context window), at most 8000 x
    # 8000 pixels each, 10 MB per base64 image, 128 MB per request. Above 20
    # images in one request a stricter per-image DIMENSION limit applies to
    # every image (the documentation's safe rule: no side over 3,000 pixels).

    # ------------------------------------------------------------------ 3 --
    show.step("3. Ask a model about the picture")
    # Put the image BEFORE the text that refers to it: the documentation says
    # Claude works best with image-then-text, as with long documents.
    question = "What is the TOTAL on this receipt? Reply with the amount only."
    picture_message = {"role": "user", "content": [as_base64, {"type": "text", "text": question}]}
    receipt_tokens = visual_tokens(width, height, "high-resolution")
    answer_with = None                                    # None = the configured back end
    if current_provider() == "ollama" and not local_model_sees_images():
        show.note("This local model is text-only, so the scripted answer is played instead. "
                  "Use a vision model (python run.py 2.4 --model NAME) or --provider claude.")
        answer_with = "offline"                           # this one call uses the script
    # The lab's Ollama adapter turns the base64 block into Ollama's own `images`
    # list. It refuses url and file sources: a local model has no Files service
    # and no fetcher. That is why this step sends base64 on every back end.
    # (The offline script cannot see a picture, so its token count is set by hand
    # to the patch formula plus the question.)
    reply = chat([picture_message], max_tokens=300, provider=answer_with,
                 offline={"text": "EUR 54.50",
                          "usage": {"input_tokens": receipt_tokens + estimate_tokens(question)}})
    show.reply(reply)
    show.value("patch formula (Claude)", f"{receipt_tokens} visual tokens for {width}x{height}")
    if "54.50" in reply.text:
        show.note("The reply contains 54.50, the total printed on the receipt.")
    elif not reply.text.strip():
        show.note(f"The reply has no text (stop_reason={reply.stop_reason}). Run the lesson again.")
    else:
        show.note("The reply does not contain 54.50, the total printed on the receipt. Models "
                  "misread small print; validate any amount you extract from a picture.")
    show.note("A local model counts image tokens its own way; the patch formula is Claude's.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. The MIME type picks the block: an ingestion router")
    # Nine files arrived at the service desk (data/04_inbox.json). For each one the
    # application must choose: a `document` block (PDF and plain text), an `image`
    # block, a `container_upload` block (data for the code execution tool to
    # compute on), convert it first, or refuse it.
    rows = []
    for item in INBOX:
        mime_type, decision, why = route(item["name"], item["size_bytes"])
        rows.append([item["name"], f"{item['size_bytes'] / 1024:,.0f} KB", decision, why])
    show.table(rows, ["file", "size", "goes in", "why"])
    # .docx and .xlsx are the classic trap: they are office formats, not text and
    # not PDF, and a document block does not accept them. Extract the text and
    # send it as text; convert to PDF instead when the pictures inside matter.
    # (The code execution sandbox CAN open a spreadsheet handed over in a
    # container_upload block. Choose that when Claude must compute over the
    # numbers rather than read them; this router keeps to reading.)
    # A PDF is read twice over: the API extracts the text of each page AND shows
    # the model a picture of the page, so charts and scans work. You pay for both
    # (the documentation gives 1,500 to 3,000 text tokens for a typical page, plus
    # the page image, at most 1,568 visual tokens per page). At most 600 pages per
    # request (100 when the request's context window is under 1M tokens), and no
    # password protection or encryption.
    show.data(block_for("file_EXAMPLE", "application/octet-stream"),
              "The odd one out: a container_upload block has no `source`")
    show.note("A container_upload block hands the file to the code execution tool, so the request "
              "must also list that tool in `tools`. This lesson shows the shape and does not send it.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Upload once, reference by file_id, delete when done")
    service: dict = {}                   # the pretend Files service (unused on Claude)
    registry: dict = {}                  # OUR table: file_id -> who owns it, what type we sent
    uploaded = []                        # metadata of every upload, for the clean-up
    try:
        for path, name, mime_type in ((REFUND_PDF, "refund_policy.pdf", "application/pdf"),
                                      (RECEIPT, "receipt.png", "image/png")):
            metadata = upload(service, path, name, mime_type)
            uploaded.append(metadata)
            # Write down, in our own database, whose file this is and which type
            # we sent. The Files API knows nothing about your end users: a file
            # belongs to the workspace. Step 6 (d) shows why the owner matters.
            registry[metadata["id"]] = {"owner": "north-street", "mime_type": mime_type}
        pdf, png = uploaded
        show.data(pdf, "What an upload returns" + ("" if on_claude else " (pretend service, documented shape)"))
        # Uploading is free; the CONTENT is billed as input tokens each time a
        # request uses it. A file cannot be edited: to change it, upload a new one.
        document = block_for(pdf["id"], registry[pdf["id"]]["mime_type"])
        document["title"] = "Refund policy"      # optional; so are `context` and
        #                                          `citations` (lesson 3.7 uses them)
        picture = block_for(png["id"], registry[png["id"]]["mime_type"])
        files_message = {"role": "user", "content": [
            document, picture,
            {"type": "text", "text": "Does the refund policy cover the parts on this receipt? One sentence."}]}
        if on_claude:
            show.data(files_message, "The message sent to Claude")
            reply = chat([files_message], max_tokens=400, offline="(not used on this back end)")
            show.reply(reply)
        else:
            show.data(claude_request([files_message], max_tokens=400), "The request this would send to Claude")
            show.note("Not sent: only the Claude API has a Files service. A local model needs the "
                      "bytes (base64) or the text itself in every request.")
    except Exception as error:   # noqa: BLE001 - e.g. a platform without the Files API
        if not on_claude:
            raise                        # nothing above can fail without the API: show the bug
        show.note(f"The Files API step failed ({type(error).__name__}: {error}). The Files API is "
                  "not offered on every platform, for example not on Amazon Bedrock.")
    finally:
        # Tidy up even when the request failed: an uploaded file stays, and counts
        # against your storage, until you delete it.
        if on_claude:
            delete_uploads(uploaded)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Five ways ingestion goes wrong (pretend service, documented status codes)")
    service, registry = {}, {}           # a fresh pretend service, the same on every back end
    pdf = fake_upload(service, "refund_policy.pdf", "application/pdf", REFUND_PDF.stat().st_size)
    registry[pdf["id"]] = {"owner": "north-street", "mime_type": "application/pdf"}
    good_block = block_for(pdf["id"], "application/pdf")
    cases = []
    # (a) The block type must match the stored MIME type. A PDF id in an image block is a 400.
    wrong_block = {"type": "image", "source": {"type": "file", "file_id": pdf["id"]}}
    cases.append(("(a) a PDF file_id inside an image block", attempt(fake_reference, service, wrong_block),
                  "build the block with block_for() from the type you recorded"))
    # (b) Files you upload can never be downloaded again; only files Claude creates
    #     (code execution, skills) can. The Files API is not your document store.
    cases.append(("(b) download a file you uploaded", attempt(fake_download, service, pdf["id"]),
                  "keep the original in your own storage"))
    # (c) One file may be at most 500 MB. A larger upload is a 413.
    too_big = attempt(fake_upload, service, "catalogue_scan.pdf", "application/pdf", 600 * 1024 * 1024)
    cases.append(("(c) upload a 600 MB scan", too_big, "check the size before uploading (route() does)"))
    # (d) The dangerous one, because NOTHING fails. A file belongs to the whole
    #     WORKSPACE, not to an end user or a conversation: any key of the workspace
    #     can use any file_id. If your handler takes a file_id from the browser,
    #     a customer of the Harbour Road branch can read North Street's document.
    from_browser = {"customer": "harbour-road", "file_id": pdf["id"]}
    leak = attempt(fake_reference, service, block_for(from_browser["file_id"], "application/pdf"))
    cases.append(("(d) use a file_id sent by the browser", leak + "   <- no error at all",
                  "look the id up in YOUR registry first (below)"))
    # (e) Shortly after deletion a file is gone for every conversation that still
    #     refers to it: "file not found" is a 404. Deleted files cannot be recovered.
    del service[pdf["id"]]               # what client.files.delete(file_id) does
    cases.append(("(e) reference a file after deleting it", attempt(fake_reference, service, good_block),
                  "delete only when no stored conversation uses it"))
    for what, result, fix in cases:
        print(f"  {what}\n      result: {result}\n      fix:    {fix}")
    # The fix for (d) is one line of ordinary code, run BEFORE any API call:
    allowed = registry.get(from_browser["file_id"], {}).get("owner") == from_browser["customer"]
    show.value("ownership check for (d)", "allowed" if allowed else "refused by our own code")
    # For hard separation between tenants, give each tenant its own workspace.
    # Also: the Files API is not eligible for zero data retention (ZDR: an
    # arrangement under which request data is not stored once the response is
    # returned; the data-retention page has the exact terms), because files are
    # kept until deleted or expired. A product with that requirement has to send the
    # content inside each request instead; check the data-retention page of the
    # documentation for which features are eligible before you design around it.

    # ------------------------------------------------------------------ 7 --
    show.step("7. A long document, laid out so it is paid for once")
    # Every service desk request starts with the same tools, the same system
    # prompt and the same long handbook; only the question changes. Prompt caching
    # lets you pay full price for that shared start once and re-read it cheaply
    # afterwards. The API matches a PREFIX of the request, laid out in a fixed
    # order: `tools`, then `system`, then `messages`. So the layout rule is:
    # STABLE THINGS FIRST, the changing thing last. See desk_request().
    # (There is also an automatic form: a top-level `cache_control` field on the
    # request, in this lab extra={"claude": {"cache_control": {"type": "ephemeral"}}}.
    # The API then places one breakpoint itself, on the LAST cacheable block. That
    # suits a growing conversation. Here the last block is the one-off question,
    # so the explicit marker at the end of the shared part is the right tool.
    # Lesson 1.7 covers the placement patterns; this lesson caches a document.)
    request = desk_request("Do you fit parts that I bring myself?")
    display = copy.deepcopy(request)     # a copy, so shortening never touches the real request
    display["messages"][0]["content"][0]["source"]["data"] = shorten(HANDBOOK)
    display["system"] = shorten(request["system"])
    display["tools"] = [f"{tool['name']} (definition not shown)" for tool in request["tools"]]
    show.data(display, "A request laid out for caching (long texts shortened for display)")
    show.value("handbook size", f"about {estimate_tokens(HANDBOOK):,} tokens (estimate)")

    # ------------------------------------------------------------------ 8 --
    show.step("8. The proof is in usage: eight requests through a toy cache")
    # `usage` reports the prompt in three parts. Their SUM is the prompt size:
    #   cache_creation_input_tokens  written to the cache now (1.25x input price
    #                                for a 5-minute entry, 2x for a 1-hour entry)
    #   cache_read_input_tokens      served from the cache (about 0.1x; less on
    #                                the newest models - see lab/pricing.py)
    #   input_tokens                 the rest, at the normal price
    question = "How long is the labour warranty?"
    runs = [
        (0, "first request", desk_request("Do you fit parts that I bring myself?")),
        (30, "30 s later, new question", desk_request(question)),
        (400, "6 min later: expired", desk_request(question)),
        # Silent invalidator 1: something that changes per request (a clock, a
        # request id, a user name) placed IN FRONT of the stable document.
        (410, "clock in system prompt", desk_request(question, opening="Time: 09:14:07. " + OPENING)),
        (420, "clock again, 10 s later", desk_request(question, opening="Time: 09:14:17. " + OPENING)),
        # Silent invalidator 2: the changing question placed before the document.
        # It is now inside the prefix, so every new question is a new key.
        (430, "question before document", desk_request("Do you sell gift cards?", question_first=True)),
        # Silent invalidator 3: the same tools in another order. Tools come
        # first, so this changes byte one. Build the list in a fixed order.
        (440, "tools in another order", desk_request(question, tools=list(reversed(TOOLS)))),
        # Not an invalidator but the same symptom: a prefix under the minimum
        # (512 tokens on the newest models, up to 4,096 on some older ones).
        (450, "one-line document + marker", desk_request(question, handbook="We open at 08:00.")),
    ]
    cache: dict = {}
    rows = []
    for now, label, request in runs:
        usage = simulate_cache(cache, now, request)
        cost = 1000 * pricing.cost_of_usage(PRICED_MODEL, usage)
        plain = 1000 * pricing.cost_usd(PRICED_MODEL, input_tokens=sum(usage.values()))
        rows.append([label, usage["input_tokens"], usage["cache_creation_input_tokens"],
                     usage["cache_read_input_tokens"], f"{cost:.2f}", f"{plain:.2f}"])
    show.table(rows, ["request", "input", "cache write", "cache read", "cost $", "no-cache cost $"])
    show.say(f"""
        Simulated, with estimated token counts. The dollar columns are the input cost of
        1,000 such requests at the list price of {PRICED_MODEL}. Read it row by row: only
        row 2 is cheap. Every other request with the long document paid the write surcharge,
        which is MORE than no caching at all, and none of them returned an error. Other
        silent invalidators: JSON built without sorted keys, a per-user system prompt,
        sections that are only sometimes there.
    """)
    # Is a breakpoint worth it? Count requests that share the prefix before it expires.
    # With caching, the first request pays the write price and each later one
    # (arriving before the entry expires) the read price; without caching, every
    # request pays 1.00.
    read = pricing.MODELS[PRICED_MODEL].cache_read / pricing.MODELS[PRICED_MODEL].input
    rows = []
    for n in (1, 2, 3, 10):
        five_minute = pricing.CACHE_WRITE_5M + (n - 1) * read
        one_hour = pricing.CACHE_WRITE_1H + (n - 1) * read
        rows.append([n, f"{n:.2f}", f"{five_minute:.2f}", f"{one_hour:.2f}"])
    show.table(rows, ["requests", "no cache", "5-minute entry", "1-hour entry"])
    show.note(f"Cost of the shared prefix, in multiples of its normal price, on {PRICED_MODEL}. "
              "A 5-minute entry pays off from the second request, a 1-hour entry from the third.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Send it: what the usage meters say on this back end")
    # The same request goes to whichever back end is configured. On Claude two
    # questions are sent, so you can watch a write turn into a read.
    questions = ["Do you fit parts that I bring myself?", "How long is the labour warranty?"]
    scripted = ("Yes. We fit parts you bring at the normal labour rate, but give no warranty "
                "on a part we did not sell (section 5, parts).")
    if not on_claude:
        questions = questions[:1]        # one call is enough where there is no cache to watch
    for question in questions:
        request = desk_request(question)
        show.value("question", question)
        reply = chat(request["messages"], system=request["system"], tools=request["tools"],
                     max_tokens=request["max_tokens"],
                     # The offline script counts only plain text, so the size of the
                     # whole rendered request is supplied here as its token estimate.
                     offline={"text": scripted,
                              "usage": {"input_tokens": estimate_tokens(json.dumps(rendered(request)))}})
        show.reply(reply)
        if reply.tool_uses:
            show.note("The model asked for a tool instead of answering from the handbook. That "
                      "is fine for this step: it is about the usage numbers.")
        written = reply.usage.get("cache_creation_input_tokens") or 0
        read_back = reply.usage.get("cache_read_input_tokens") or 0
        show.value("cache meters", f"written={written}  read={read_back}  "
                                   f"uncached input={reply.usage.get('input_tokens', 0)}")
        if on_claude and read_back:
            show.note("READ: the prefix was served from the cache at the reduced price.")
        elif on_claude and written:
            show.note("WRITTEN: the prefix was stored. The next request within 5 minutes can read it.")
        elif on_claude:
            show.note("Neither written nor read. The usual reason: the prefix is shorter than "
                      "this model's minimum cacheable length. No error told you.")
    if on_claude:
        show.say("""
            Expect a write, then a read. If the first request already shows a read, an entry
            from an earlier run of this lesson was still alive.
        """)
    else:
        show.say("""
            Written and read are both 0 here, and always will be: only the Claude API has
            this cache and these meters. A local model has no cache you control and bills
            nothing. Rows 1 and 2 of the table in step 8 are the pattern to look for on Claude:
            a write, then a read. With --provider claude this step sends two real requests.
        """)
    # Two more facts for production. Caches are isolated per workspace on the
    # Claude API (per organisation on Amazon Bedrock and Google Cloud). And an
    # entry can only be read once the first response has started streaming, so
    # ten identical requests fired at the same instant all pay full price: send
    # one, wait for its first token, then send the rest.

    show.takeaways([
        "An image costs ceil(width/28) x ceil(height/28) tokens after any downscaling. "
        "Shrink pictures to what the task needs before you send them.",
        "The MIME type picks the block (document, image, container_upload); .docx and .xlsx "
        "do not go in a document block, so convert them first. The router is ordinary code "
        "you can test without a model.",
        "Upload once and reference by file_id, but keep your own table of who owns each id: "
        "a file_id is valid for the whole workspace and must never come from the browser.",
        "Lay requests out stable-first: tools, system, long documents, then the changing question.",
        "Caching is proven by the usage numbers, never by the presence of cache_control. "
        "Check them again whenever the code that builds the prompt changes.",
    ])

    # TRY THIS
    # --------
    # 1. In step 2 add ("phone photo", 3024, 4032) to `sizes`. How much of it does
    #    each tier actually look at, and what do 1,000 of them cost?
    # 2. In step 8 change the 400 to 300 in the third run. The entry was last read
    #    at second 30, so it lives until 330: the row turns from a write into a read.
    # 3. In step 8 give the "question before document" run the question from row 2
    #    ("How long is the labour warranty?"). Does it become a read? Why not?
    #    (Hint: compare the order of the pieces, not just their text.)
    # 4. In step 6 register the file for "harbour-road" instead and watch the
    #    ownership check change. Then think: where does that table live in your product?


if __name__ == "__main__":
    run_lesson(main)
