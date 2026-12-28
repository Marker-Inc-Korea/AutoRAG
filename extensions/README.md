# AutoRAG Extensions Registry

Official monorepo registry for AutoRAG & Dazzi datasource and automation extensions.

Merged extensions in this directory are automatically packaged by GitHub Actions (`.github/workflows/extensions-publish.yml`) and published to the rolling `extensions-registry` GitHub Release:

```text
https://github.com/Marker-Inc-Korea/AutoRAG/releases/download/extensions-registry/registry.json
```

## Contributing an Extension

1. Scaffold a new extension:
   ```bash
   autorag ext create my-extension --kind datasource
   ```
2. Move it into `extensions/my-extension/` and include:
   - `extension.json` (manifest with `permissions`, `configSchema`, `icon`, `readme`, and optional `screenshots`)
   - Readable source code only (no minified/obfuscated files or prebuilt binaries; max 512 KB per file, 2 MB total)
   - `icon.svg` (or PNG) and `README.md`
3. Test locally and run the security audit:
   ```bash
   autorag ext install ./extensions/my-extension --yes
   node scripts/extensions/audit-extension.mjs extensions/my-extension
   ```
4. Open a DCO-signed PR (`git commit -s`) to `Marker-Inc-Korea/AutoRAG`.

## Security & Revocation

- Every PR runs `.github/workflows/extensions-pr.yml` to verify manifest schema, declared vs. actual permissions, file size limits, and sandboxed tests.
- To revoke a compromised extension or version, add an entry to `extensions/revoked.json` and merge to `main`. Clients automatically disable revoked extensions on their next registry refresh.
