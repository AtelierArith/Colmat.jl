# 開発の進め方

このページでは、Colmat.jl の開発で日常的に行う作業を扱います。ビルド、固定している Rust ソース、
書式、ドキュメントです。開発者ガイドの他のページでは、次の内容を詳しく説明します。

- [アーキテクチャ](developer/architecture.md): 層構造とソースコードの対応
- [Colmat を LBT に登録する仕組み](developer/loading.md): `load_backend` が行うこと
- [ルーチンの追加と変更](developer/adding-routines.md)
- [テストと実行の検証記録](developer/testing.md)

## リポジトリの構成

| パス | 内容 |
|---|---|
| `src/Colmat.jl`、`src/backend.jl` | Julia パッケージ本体。モジュールの定義、LBT への登録、フォールバックの表、スレッド設定関数 |
| `deps/build.jl`、`deps/Project.toml` | ビルドスクリプトと、それが使う Julia の依存関係 |
| `deps/upstream.toml` | 固定している colmat-rs ソースのリポジトリとリビジョン |
| `deps/rust/` | `colmat-blas` クレート。BLAS・LAPACK・CBLAS・LAPACKE のアダプター |
| `deps/colmat-rs/` | colmat-rs のチェックアウト。ビルドが作成します（Git の追跡対象外） |
| `deps/usr/lib/` | インストールされた共有ライブラリ（Git の追跡対象外） |
| `test/` | Julia のテスト。`test/groups/` でグループ分けしています。ABI の実行記録の仕組みも含みます |
| `docs/src/` | このマニュアル（`en/`、`ja/`）、共通のレポート（`reference/`）、生成データ（`assets/`） |
| `docs/*.py`、`docs/lbt-capabilities.json`、`docs/tests/` | シンボル一覧の生成スクリプト、その入力、そのテスト |
| `docs/audits/` | 個別の検証・監査作業の記録 |
| `benchmarks/` | バックエンドの比較と監査用のベンチマーク |
| `examples/poc.jl` | CI がテストの後に実行する例 |

ルートの `Project.toml` は、`test` と `docs` のプロジェクトを含むワークスペースを宣言しています。
そのため、3 つのプロジェクトはルートの `Manifest.toml` を共有します。

## ビルドと再ビルド

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.build("Colmat")'
```

`Pkg.build` は `deps/build.jl` を実行します。その手順は
[インストール](installation.md#ビルドが行うこと)に示しています。Rust のアダプターを繰り返し
修正している間は、同じ Cargo のコマンドを直接実行し、ライブラリを自分でコピーしても構いません。

```sh
cargo build --release --locked --manifest-path deps/rust/Cargo.toml
cp deps/rust/target/release/libcolmat_blas.so deps/usr/lib/   # macOS では .dylib
```

ライブラリを置き換えた後は、新しい Julia プロセスを起動してください。
実行中のプロセスは、開いたときのライブラリを使い続けます。

## プルリクエストの前に確認すること

```sh
cargo fmt --manifest-path deps/rust/Cargo.toml --check
cargo test --manifest-path deps/rust/Cargo.toml --locked
python3 -m unittest discover -s docs/tests -v
julia --project -e 'using Pkg; Pkg.test()'
julia --project examples/poc.jl
```

これらは `.github/workflows/ci.yml` の手順で、CI は Linux と macOS で実行します。
ドキュメントのワークフローは、これに加えてこのマニュアルをビルドします。
テストスイートについては[テストと実行の検証記録](developer/testing.md)で説明します。
ハッシュ対象のソースを変更したときは、コミット済みの検証記録の更新が必要になる点もそこで扱います。

Julia のコードは JuliaFormatter の Blue スタイル（`.JuliaFormatter.toml`）で整形します。
Rust のコードは `cargo fmt` で整形します。CI は、整形されていない Rust のコードを受け付けません。

## 固定している Rust ソースを更新する

Colmat は、colmat-rs の特定の 1 コミットに対してビルドします。

1. `deps/colmat-rs` で目的のコミットをチェックアウトします。
2. `deps/upstream.toml` の `revision` を、そのコミットに書き換えます。
3. 依存関係が変わった場合は `deps/rust/Cargo.lock` を更新します
   （該当するパッケージに対して `cargo update --manifest-path deps/rust/Cargo.toml`）。
4. ビルドし、新しい Julia プロセスで Rust と Julia のテストを実行します。
5. シンボル一覧と実行の検証記録を再生成します。どちらもネイティブ側のリビジョンを記録しているためです。
   [テストと実行の検証記録](developer/testing.md)を参照してください。

Colmat.jl 側の修正を `deps/colmat-rs` のチェックアウトに入れないでください。
追跡対象のファイルが変更されているとビルドは停止しますし、そうした変更は他の利用者に届きません。

## ドキュメントをビルドする

このマニュアルは Documenter.jl と DocumenterVitepress.jl を使います。ビルド時に Colmat を読み込むので、
先に共有ライブラリをビルドしておく必要があります。

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate(; workspace=true)'
julia --project=docs docs/make.jl
npm --prefix docs exec -- vitepress preview docs/build/.documenter --port 8000
```

最後のコマンドは、`http://127.0.0.1:8000` でローカルのプレビューを表示します。
`docs/make.jl` がデプロイを行うのは `--deploy` を付けて呼んだときだけで、ドキュメントのワークフローが
`main` へのプッシュとバージョンタグに対してそうします。

マニュアルを編集するときの規則は次のとおりです。

- **両方の言語をそろえる。** すべてのガイドは、`docs/src/en/` と `docs/src/ja/` の同じ相対パスにあります。
  ページの追加、移動、削除は両方で行ってください。
- **ページを `docs/make.jl` に登録する。** 最上位のグループの順序（index、English、日本語、共通レポート）は
  変えないでください。`docs/src/.vitepress/config.mts` がサイドバーのグループを位置で読み取っており、
  各言語の最初の項目がホームページであることも前提にしています。
- **古い URL を残す。** 言語の接頭辞なしで公開されていたページを移動するときは、`config.mts` の
  `movedPages` に追加してください。リダイレクト用のページが生成されます。
- **docstring は 1 か所にだけ載せる。** `@docs` ブロックは英語の
  [Public API](../en/reference/api.md) ページにあります。日本語のページは同じ関数を文章で説明し、
  そこへリンクします。
- **doctest の出力をプラットフォームに依存させない。** ドキュメントのワークフローは Linux で動き、
  開発者は他の環境でもビルドします。`jldoctest` の出力に、ライブラリのファイル名、CPU 数、スレッド数を
  出さないでください。代わりに `Colmat.backend_library()` と比較します。
- **生成されたファイルを手で編集しない。** `docs/src/reference/lbt-inventory.md` と
  `docs/src/assets/` のファイルは `docs/generate_lbt_inventory.py` が書き出します。
  `docs/src/reference/support-matrix.md` の冒頭の表は `test/support_matrix.jl` が生成します。

公開名に対応する docstring の掲載がない場合と、doctest が失敗した場合、ドキュメントのビルドは失敗します。
[対応範囲のページ](reference/coverage.md)の doctest の一つは、ドキュメントに書いた登録シンボル数を、
実際の LBT の表と照合します。

## ベンチマーク

`benchmarks/run.sh` は、バックエンドとスレッド数の組ごとに 1 プロセスを使って、Colmat を
他のバックエンドと比較します。オプションと出力ファイルは `benchmarks/README.md` に書いてあります。
比較するときは要素型、サイズ、スレッド数をそろえ、ハードウェアを明記してください。
