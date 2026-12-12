# Versioned prompts

`v2.md` and `v3.md` are system prompts kept as plain files. They contain the
prompt and nothing else, so the bytes on disk are exactly what is sent.

`manifest.json` records, for each version, the SHA-256 of the file, the
model it was evaluated with and its score (the scores are invented).

`releases/current.json` and `releases/previous.json` at the workspace root
each pin one prompt version, its hash and a model id. Together they answer
"what exactly is running?" and make a rollback a one-file change.

What changed from v2 to v3: an urgency field, a rule for unclear messages
and a fixed JSON output shape.

To check a hash yourself (LF line endings):

```text
python -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read().replace(b'\r\n',b'\n')).hexdigest())" prompts/triage/v3.md
```
