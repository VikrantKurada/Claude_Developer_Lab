# deploy-kit plugin

A minimal plugin whose point is its manifest: it DEPENDS on other plugins.

```json
"dependencies": [
  "audit-logger",
  { "name": "secrets-vault", "version": "~2.1.0" }
]
```

- `"audit-logger"` - a bare name. Any version is accepted, and the name is
  looked up in the same marketplace as this plugin.
- `{ "name": "secrets-vault", "version": "~2.1.0" }` - a version range.
  `~2.1.0` accepts 2.1.x patch releases and never moves to 2.2.

The two dependencies are NOT in this workspace. They are names only, so that
the manifest shows both forms. Installing this plugin for real would need a
marketplace that also lists `audit-logger` and `secrets-vault`.

Pinning a range is how a team stops a dependency update from changing
behaviour underneath them: the upgrade happens when someone widens the range
on purpose, after testing.
