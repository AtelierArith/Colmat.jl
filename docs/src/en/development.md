# Development workflow

This page covers the day-to-day tasks of working on Colmat.jl: building, the pinned Rust
source, formatting, and the documentation. The other pages of the developer guide go
deeper:

- [Architecture](developer/architecture.md): the layers and the source map.
- [How Colmat registers with LBT](developer/loading.md): what `load_backend` does.
- [Adding and changing routines](developer/adding-routines.md).
- [Tests and execution evidence](developer/testing.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/Colmat.jl`, `src/backend.jl` | The Julia package: module definition, LBT registration, fallback table, thread functions |
| `deps/build.jl`, `deps/Project.toml` | The build script and its Julia dependencies |
| `deps/upstream.toml` | Repository and revision of the pinned colmat-rs source |
| `deps/rust/` | The `colmat-blas` crate: the BLAS / LAPACK / CBLAS / LAPACKE adapter |
| `deps/colmat-rs/` | Checkout of colmat-rs, created by the build (not tracked) |
| `deps/usr/lib/` | The installed shared library (not tracked) |
| `test/` | Julia tests, grouped in `test/groups/`, and the ABI evidence recorder |
| `docs/src/` | This manual (`en/`, `ja/`), shared reports (`reference/`), and generated data (`assets/`) |
| `docs/*.py`, `docs/lbt-capabilities.json`, `docs/tests/` | The symbol inventory generator, its inputs, and its tests |
| `docs/audits/` | Records of individual verification and audit work |
| `benchmarks/` | Backend comparison and audit benchmarks |
| `examples/poc.jl` | The example that CI runs after the tests |

The root `Project.toml` declares a workspace with the `test` and `docs` projects, so all
three share the root `Manifest.toml`.

## Build and rebuild

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.build("Colmat")'
```

`Pkg.build` runs `deps/build.jl`; [Installation](installation.md#What-the-build-does)
lists its steps. While iterating on the Rust adapter you can run the same Cargo command
directly and copy the library yourself:

```sh
cargo build --release --locked --manifest-path deps/rust/Cargo.toml
cp deps/rust/target/release/libcolmat_blas.so deps/usr/lib/   # .dylib on macOS
```

Start a new Julia process after replacing the library. A running process keeps the
library it opened.

## Checks before a pull request

```sh
cargo fmt --manifest-path deps/rust/Cargo.toml --check
cargo test --manifest-path deps/rust/Cargo.toml --locked
python3 -m unittest discover -s docs/tests -v
julia --project -e 'using Pkg; Pkg.test()'
julia --project examples/poc.jl
```

These are the steps of `.github/workflows/ci.yml`, which runs them on Linux and macOS.
The documentation workflow additionally builds this manual.
[Tests and execution evidence](developer/testing.md) explains the test suite, including
the fact that a change to hashed sources requires refreshing the committed evidence.

Julia code is formatted with JuliaFormatter in Blue style (`.JuliaFormatter.toml`). Rust
code is formatted with `cargo fmt`; CI rejects unformatted Rust.

## Updating the pinned Rust source

Colmat builds against one exact colmat-rs commit.

1. Check out the desired commit in `deps/colmat-rs`.
2. Set `revision` in `deps/upstream.toml` to that commit.
3. Update `deps/rust/Cargo.lock` if dependencies changed
   (`cargo update --manifest-path deps/rust/Cargo.toml` for the affected packages).
4. Build, then run the Rust and Julia tests in a new Julia process.
5. Regenerate the symbol inventory and the execution evidence, because both record the
   native revision; see [Tests and execution evidence](developer/testing.md).

Do not put Colmat.jl-side fixes into the `deps/colmat-rs` checkout. The build stops when
tracked files there are modified, and such changes would not reach other users.

## Building the documentation

The manual uses Documenter.jl with DocumenterVitepress.jl. Building it loads Colmat, so
the shared library must be built first.

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate(; workspace=true)'
julia --project=docs docs/make.jl
npm --prefix docs exec -- vitepress preview docs/build/.documenter --port 8000
```

The last command serves a local preview at `http://127.0.0.1:8000`. `docs/make.jl` deploys
only when called with `--deploy`, which the documentation workflow does for pushes to
`main` and for version tags.

Rules for editing the manual:

- **Keep both languages in step.** Every guide exists at the same relative path under
  `docs/src/en/` and `docs/src/ja/`. Add, move, or delete pages in both.
- **Register pages in `docs/make.jl`.** Keep the order of the top-level groups (index,
  English, 日本語, shared reports): `docs/src/.vitepress/config.mts` reads the sidebar
  groups by position and expects each language's home page first.
- **Keep old URLs alive.** When a page that was published without a language prefix moves,
  list it in `movedPages` in `config.mts`, which generates redirect pages.
- **Docstrings appear once.** The `@docs` block is on the English
  [Public API](reference/api.md) page. The Japanese page describes the same functions in
  prose and links there.
- **Keep doctest output independent of the platform.** The documentation workflow runs on
  Linux, and contributors build on other systems. Do not show library file names, CPU
  counts, or thread counts in `jldoctest` output. Compare against
  `Colmat.backend_library()` instead.
- **Do not edit generated files by hand.** `docs/src/reference/lbt-inventory.md` and the
  files in `docs/src/assets/` are written by `docs/generate_lbt_inventory.py`. The opening
  table of `docs/src/reference/support-matrix.md` comes from `test/support_matrix.jl`.

The documentation build fails on a public name without a docstring entry and on a failing
doctest. One doctest on the [coverage page](reference/coverage.md) compares the documented
number of registered symbols with the live LBT tables.

## Benchmarks

`benchmarks/run.sh` compares Colmat with other backends, one process per backend and
thread count. `benchmarks/README.md` describes the options and the output files. Use the
same element type, sizes, and thread counts when you compare, and state the hardware.
