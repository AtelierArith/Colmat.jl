# インストール

## 必要な環境

- Julia 1.13
- Git
- ビルド用の依存関係を初回に取得するためのネットワーク接続

ネイティブコードのリンクに必要な OS の開発ツールを用意してください。CI では Linux と macOS を検証しています。
`PATH` に Cargo があれば、ビルドはそれを使います。この場合は Rust 1.89 以降が必要です。
Cargo がなければ、対応プラットフォームでは [RustToolChain.jl](https://github.com/AtelierArith/RustToolChain.jl)
が Rust ツールチェーンを提供します。

## リポジトリからビルドする

リポジトリのルートで次のコマンドを実行します。

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.build("Colmat")'
julia --project examples/poc.jl
```

このチェックアウトを別の Julia プロジェクトから使うには、そのプロジェクトで次を実行します。

```julia
using Pkg
Pkg.develop(path="/absolute/path/to/Colmat.jl")
Pkg.build("Colmat")
```

ビルド後、新しい Julia プロセスで `using Colmat, LinearAlgebra` を実行します。
Rust ソースの取得とコンパイルはビルド時に行われます。

## ビルドの内容

1. `deps/build.jl` は、Rust のソースがなければ `deps/colmat-rs` に取得します。
2. チェックアウトのコミットが `deps/upstream.toml` のリビジョンと一致するか確認します。
3. `cargo build --release --locked` で BLAS 共有ライブラリをビルドします。
4. 共有ライブラリを `deps/usr/lib` に配置します。

Rust のソースと Cargo の依存関係は、それぞれ `deps/upstream.toml` と
`deps/rust/Cargo.lock` で固定されています。既存のチェックアウトのコミットが指定と異なるか、
追跡対象のファイルに変更がある場合、ビルドは停止します。

ビルド用の Julia 依存関係は `deps/Project.toml`、ドキュメント用は `docs/Project.toml` にあります。
RustCall のインストールは不要です。共有ライブラリを再ビルドしたら Julia を再起動してください。
ビルドや読み込みに失敗した場合は[トラブルシューティング](troubleshooting.md)を参照してください。
