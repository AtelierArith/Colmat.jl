# Documentation development

The public manual is available in [English](src/en/index.md) and [Japanese](src/ja/index.md).
It is built with Documenter.jl and DocumenterVitepress.jl.
Run the following from the repository root.

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate(; workspace=true); Pkg.build("Colmat")'
julia --project=docs docs/make.jl
npm --prefix docs exec -- vitepress preview docs/build/.documenter --port 8000
```

Open `http://127.0.0.1:8000` in a browser.
Because building the documentation loads the public API, Colmat must be built natively.
The documentation environment is part of the root Julia workspace and uses the root Manifest.

Keep corresponding guides at the same relative path in `src/en/` and `src/ja/`.
Manage the page structure in `make.jl` and the display settings in `src/.vitepress/config.mts`.
Both translations link to the shared evidence in `src/reference/`. The public API docstrings
are included on the English API page and linked from the Japanese page.
The documentation build checks these docstrings and runs the `jldoctest` examples in both languages.

- [Implementation status](implementation-status.md) points to the current manual.
- [API mapping](public-api-mapping.md) also refers to the same public manual.
- For the old API ledger and reproducers, see the Git history described in [the redesign](src/en/migration.md).

Deployment to GitHub Pages is managed by `.github/workflows/documentation.yml`.
The local `docs/make.jl` does not publish anything; it only runs deployment when `--deploy` is given.
