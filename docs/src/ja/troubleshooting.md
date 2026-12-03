# トラブルシューティング

## 最初に確認すること

```julia
using Colmat, LinearAlgebra

Colmat.backend_library()          # 共有ライブラリのパス
isfile(Colmat.backend_library())  # true でなければならない
BLAS.get_config()                 # Colmat が ILP64 と LP64 の両方に現れるはず
Colmat.get_num_threads(), BLAS.get_num_threads()
```

特定のルーチンを、特定の整数インターフェースでどのライブラリが担当しているかを調べるには、次を実行します。

```julia
BLAS.lbt_find_backing_library("dgetrf_", :ilp64)
```

結果は、LBT の項目の先にあるライブラリを示します。それが Colmat であっても、Colmat が特定の
オプションを保存済みの実装へ委譲することはあります。
[バックエンドとフォールバック](manual/backend.md)を参照してください。

## ビルドの問題

### `Colmat's BLAS library is missing`

このチェックアウトの共有ライブラリがビルドされていません。Colmat を使う Julia プロジェクトで
ビルドし、Julia を再起動してください。

```julia
using Pkg
Pkg.build("Colmat")
```

### ビルドが失敗する

Colmat のディレクトリにある `deps/build.log` を確認してください。よくある原因は次のとおりです。

- Git が使えない、または初回のビルド中にネットワークに接続できない。
- `PATH` 上の Cargo が、1.89 より古い Rust ツールチェーンのものである。更新するか、
  `PATH` から外して RustToolChain.jl のツールチェーンが使われるようにしてください。
- OS のリンカーまたは C のツールチェーンがない。

### `Colmat source is at …; expected …`

`deps/colmat-rs` のチェックアウトが、`deps/upstream.toml` で固定したリビジョンになっていません。
次のコマンドで状態を確認できます。

```sh
git -C deps/colmat-rs rev-parse HEAD
git -C deps/colmat-rs status --short
cat deps/upstream.toml
```

固定したリビジョンをチェックアウトするか、`deps/colmat-rs` を削除して次のビルドでクローンし直してください。
固定するリビジョンを意図的に更新する場合は、
[開発の進め方](development.md#固定している-Rust-ソースを更新する)を参照してください。

### `Colmat source has local changes`

`deps/colmat-rs` の追跡対象のファイルが変更されています。変更を別の場所に保存し、チェックアウトを
元に戻してください。ビルドは、固定したリビジョンと異なるソースツリーをコンパイルしません。

## 読み込みの問題

### `Unsupported Colmat BLAS ABI`

Julia のコードと共有ライブラリが、パッケージの異なるバージョンのものです。
Colmat を再ビルドし、Julia を再起動してください。

### `Colmat … requires an existing ILP64 … backend`

Colmat は LAPACK の一部のオプションを、それまで登録されていたライブラリに委譲します。
そのライブラリが読み込み時に必要です。メッセージは、ILP64 の担当ライブラリがないルーチン群を示しています。
標準の 64 ビット版 Julia のセッションでは OpenBLAS がすべてを提供するので、このエラーは
BLAS の設定が変更されていることを意味します。たとえば、LAPACK を持たないバックエンドを
`clear=true` で読み込んだ場合や、LP64 だけの構成の場合です。

このエラーが起きたとき、LBT の転送表は変更されていません。`using Colmat` の最中に起きた場合は、
新しい Julia セッションを起動し、完全な ILP64 の LAPACK を提供するバックエンドを Colmat より前に
読み込んでください。Colmat を読み込んだ後の `Colmat.load_backend()` がこのエラーで失敗した場合は、
バックエンドの構成を直してから、もう一度 `Colmat.load_backend()` を呼んでください。

### `Could not register Colmat BLAS symbols`

LBT が、ある整数インターフェースについてライブラリ内にシンボルを見つけられませんでした。
`Colmat.backend_library()` が現在のチェックアウトとプラットフォーム用にビルドしたライブラリであることを
確認し、再ビルドしてください。

## 実行時の疑問

### `BLAS.get_config()` に OpenBLAS が残っている

これは想定どおりです。OpenBLAS は、Colmat が提供しないルーチンと、Colmat が委譲するオプションを担当します。
一覧の順序は、ルーチンを実行するライブラリを決めません。このページの冒頭の方法でルーチンを
問い合わせてください。

### 計算が Colmat を使っていないように見える

次の順に確認してください。

1. 要素型。BLAS・LAPACK に到達するのは `Float32`、`Float64`、`ComplexF32`、`ComplexF64` だけです。
2. 配列の型。疎行列や、ストライド付きでない配列は別のコードを使います。
3. サイズ。2×2・3×3 の積と、短いベクトルのノルムは Julia が自分で計算します。
4. ルーチン。[線型代数ユーザー向けガイド](manual/linear-algebra.md)で調べるか、LBT に問い合わせてください。

### 結果が OpenBLAS とわずかに異なる

丸め誤差程度の違いや、固有ベクトル・特異ベクトルの符号や位相の違いは、バックエンド間で起こりうるものです。
[数値的に異なりうる点](manual/linear-algebra.md#数値的に異なりうる点)を参照してください。
それを超えて結果が誤っている場合は、行列、呼び出し、`BLAS.get_config()` の出力を添えて
Issue を作成してください。

### 別のバックエンドを読み込んだら、そちらに切り替わった

ルーチンは、最後に登録したバックエンドが担当します。並行して動いている数値計算を止めてから、
`Colmat.load_backend()` を呼んでください。

### スレッド数が一致しない

`Colmat.get_num_threads()` は Colmat の並列幅を返します。`BLAS.get_num_threads()` は、
読み込み済みの全ライブラリの中で最大の値を返します。すべてを設定するには
`BLAS.set_num_threads(n)` を使ってください。[スレッド設定](manual/threading.md)を参照してください。

### スレッドが過剰に割り当てられている

BLAS を呼ぶ Julia スレッドごとに、Colmat の専用チームが使われます。外側のループを Julia のスレッドで
並列化するときは、`BLAS.set_num_threads` で並列幅を下げてください。

### OpenBLAS に戻すには

Colmat を読み込まずに、新しい Julia セッションを起動してください。読み込みを取り消す関数はありません。

### `FaerMatrix` などの古い名前が定義されていない

`FaerMatrix`、`FaerScratch`、`FaerTeam`、`with_resource` などの名前は、バージョン 0.2 で削除しました。
通常の配列と `LinearAlgebra` を使ってください。[バージョン 0.2 の設計変更](migration.md)を参照してください。
