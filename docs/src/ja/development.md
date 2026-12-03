# 開発手順

## リポジトリの構成

- `src/Colmat.jl` はモジュールと読み込み時の初期化を定義します。
- `src/backend.jl` は共有ライブラリの場所、LBT への登録、スレッド設定を管理します。
- `deps/rust/src/abi.rs` は Fortran BLAS の LP64・ILP64 エントリーポイントを含みます。
- `deps/rust/src/cblas.rs` と `deps/rust/src/lapacke/` は BLAS・LAPACK の C インターフェースを実装します。
- `deps/rust/src/lib.rs` は Rust 側のフォールバックを管理します。
- `deps/rust/src/kernels.rs` は配列の借用と Rust 側の計算を実装します。
- `deps/rust/src/threading.rs` は OS スレッドごとのプールと並列幅を管理します。
- `deps/upstream.toml` と `deps/rust/Cargo.lock` はソースと依存関係を固定します。

読み込み時の経路については[Colmat を LBT に登録する仕組み](developer/loading.md)を参照してください。

## 検証

```sh
cargo fmt --manifest-path deps/rust/Cargo.toml --check
cargo test --manifest-path deps/rust/Cargo.toml --locked
julia --project -e 'using Pkg; Pkg.build("Colmat"); Pkg.test()'
```

`Pkg.test()` は Julia のテストグループを既定で最大 4 つのワーカープロセスで実行します。
ワーカーはそれぞれ独自の LBT 設定を持ちます。
全体を実行すると、グループごとの ABI 呼び出し記録を集約して対応範囲を検証し、
`test-output/abi-execution.toml` に書き出します。

```sh
julia --project -e 'using Pkg; Pkg.test(; test_args=["--list"])'
julia --project -e 'using Pkg; Pkg.test(; test_args=["structured_lapack"])'
COLMAT_TEST_SERIAL=true julia --project -e 'using Pkg; Pkg.test()'
```

2 番目のコマンドは 1 グループだけを実行します。
ABI の対応範囲を検証して実行記録を書き出すには、追跡ファイルに変更のない Git チェックアウトで全グループを実行します。

テストは LP64・ILP64 の転送先、スカラー演算の参照値、転置と複素共役、パディング、
負のストライド、ゼロ係数、空の配列、三角行列の演算、スレッド設定、LAPACK のフォールバックを検証します。
Julia 標準の BLAS テストも、同じプロセス内の転送設定で実行します。
旧版の記録の参照方法は[バージョン 0.2 の設計変更](migration.md)にあります。

## 上流の更新

`deps/colmat-rs` を目的のコミットでチェックアウトし、`deps/upstream.toml` も同じリビジョンに更新します。
必要に応じて `Cargo.lock` を更新し、ビルドとテストを実行します。
Colmat.jl 側の修正は、依存先の作業ツリーと分けてください。
共有ライブラリを再ビルドしたら、新しい Julia プロセスで検証します。

## BLAS シンボルの追加

`abi.rs` に LP64 と ILP64 のエントリーポイントを用意し、`kernels.rs` の計算につなぎます。
複素数の係数と戻り値、負のストライド、ゼロ係数、三角行列の未使用領域や単位対角を読み取らない条件など、
各ルーチンの呼び出し規約を守ります。

Julia の配列は呼び出しの間だけ借用します。Rust 側へ所有権を移したり、呼び出し後までポインターを保存したりしないでください。
LBT 経由と共有ライブラリの直接呼び出しの両方で転送先と結果を確認し、[BLAS の対応範囲](reference/coverage.md)を更新します。

LAPACK ルーチンが共通のフォールバック登録を使って既存の ILP64 実装に処理を委譲する場合は、
`src/backend.jl` のグループ番号とスロットの順序を、Rust 側の登録処理およびルーチンの互換層とそろえます。

## ドキュメントの検証

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate(; workspace=true)'
julia --project=docs docs/make.jl
```

ビルド時には公開 API の掲載漏れを検査し、両言語の doctest を実行します。
シンボル数を検証する doctest は、実際の LBT 登録を照合します。
公開例は `examples/poc.jl` でも実行できます。

## 計測結果と LBT の対応表の更新

Julia API の対応表を更新するには、ビルド後に新しい Julia プロセスで計測します。
次のコマンドで Markdown を一時ファイルに出力し、
[共有の計測結果](../reference/support-matrix.md)の冒頭の計測表を更新します。
後半には、個別の検証記録が続きます。

```sh
julia --project=test test/support_matrix.jl --output=/tmp/colmat-support-matrix.md
```

LBT の全シンボルを対象とした監査表は、次の手順で更新して検証します。
再生成には Python 3.11 以降が必要です。

```sh
python3 docs/generate_lbt_inventory.py
julia --project=test test/lbt_inventory.jl
```

`docs/lbt-capabilities.json` に公開 API についての根拠と制約を記録し、
標準シンボルを TSV に出力します。`test/lbt_inventory.jl` は重複の有無と、
シンボル集合および LP64・ILP64 の登録状況が実際の LBT と一致することを確認します。

`deps/generate_symmetric.py` は自己随伴固有値分解の型と整数 ABI ごとの C シグネチャを
`lapack_symmetric.rs` に出力します。スクリプトを変更して再生成したら、出力に Rustfmt を実行してください。
