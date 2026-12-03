# インストール

Colmat.jl はソースからビルドします。ビルドでは Rust の共有ライブラリを一度だけコンパイルします。
その後のパッケージ読み込みでは、コンパイルもダウンロードも行いません。

## 必要なもの

| 必要なもの | 補足 |
|---|---|
| Julia 1.13 | パッケージと `LinearAlgebra` の互換性指定は 1.13 を対象にしています。 |
| Git | ビルド時に、固定したリビジョンの Rust ソースを取得します。 |
| Rust 1.89 以降 | `PATH` に Cargo があればそれを使います。なければ [RustToolChain.jl](https://github.com/AtelierArith/RustToolChain.jl) が、対応プラットフォームでツールチェーンを用意します。 |
| ネイティブコードのリンク環境 | ネイティブコードのビルドに OS が通常提供するコンパイラとリンカーです。 |
| ネットワーク接続 | 初回のビルドで Rust ソースと Cargo の依存関係を取得するために必要です。 |

CI では Linux と macOS でビルドとテストを行っています。

## チェックアウトからビルドする

リポジトリのルートで次を実行します。

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.build("Colmat")'
julia --project examples/poc.jl
```

2 行目は小さな例を実行し、BLAS の設定を表示します。

別の Julia プロジェクトからこのチェックアウトを使うには、開発用パッケージとして追加してからビルドします。

```julia
using Pkg
Pkg.develop(path="/absolute/path/to/Colmat.jl")
Pkg.build("Colmat")
```

その後、新しい Julia プロセスで `using Colmat, LinearAlgebra` を実行します。

## インストールを確認する

`Colmat.backend_library()` は、ビルドがインストールした共有ライブラリのパスを返します。
読み込み後は、このライブラリが両方の整数インターフェースについて BLAS の設定に現れます。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> isfile(Colmat.backend_library())
true

julia> own = realpath(Colmat.backend_library());

julia> sort([lib.interface for lib in BLAS.get_config().loaded_libs if realpath(lib.libname) == own])
2-element Vector{Symbol}:
 :ilp64
 :lp64
```

## ビルドが行うこと

`deps/build.jl` は次の手順を順に実行します。

1. `deps/colmat-rs` がなければ、`deps/upstream.toml` に書かれたリポジトリをクローンし、
   固定したリビジョンをチェックアウトします。
2. チェックアウトの `HEAD` がそのリビジョンと一致し、追跡対象のファイルに変更がないことを確認します。
   そうでなければ停止します。
3. `deps/rust` のクレートを `cargo build --release --locked` でビルドします。
4. 生成物を `deps/usr/lib/libcolmat_blas.<ext>` にコピーします。`<ext>` はプラットフォームの
   共有ライブラリの拡張子です。

Rust ソースのリビジョンは `deps/upstream.toml` で、Cargo の依存関係は `deps/rust/Cargo.lock` で
固定しています。ビルドが上流の新しいコミットへ勝手に進むことはありません。
Cargo の設定にあるラッパーがビルドを妨げないよう、ビルド中は `RUSTC_WRAPPER` と
`RUSTC_WORKSPACE_WRAPPER` を無効にします。

ビルドスクリプトだけが使う Julia パッケージは `deps/Project.toml` に宣言しています。
Colmat 自体が依存するのは標準ライブラリの `LinearAlgebra` と `Libdl` だけです。

## 再ビルド

チェックアウトを更新したら `Pkg.build("Colmat")` をもう一度実行し、Julia を再起動します。
実行中の Julia プロセスは、Colmat を最初に読み込んだときに開いたライブラリを使い続けます。

ビルドや最初の読み込みに失敗する場合は、[トラブルシューティング](troubleshooting.md)を参照してください。
