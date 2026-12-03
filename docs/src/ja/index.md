# Colmat.jl

Colmat.jl は Julia の BLAS・LAPACK バックエンドです。数値計算の中身は Rust のライブラリ
[colmat](https://github.com/tensor4all/colmat-rs) が担います。`using Colmat` を実行すると、
`A * B`、`A \ b`、`lu`、`qr`、`svd`、`eigen` など、普段使っている `LinearAlgebra` の関数が、
通常の Julia 配列に対して Colmat で実行されるようになります。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [4.0 1; 1 3]; b = [1.0, 2.0];

julia> x = A \ b;            # LU 分解と求解

julia> A * x ≈ b
true

julia> F = svd(A); F.U * Diagonal(F.S) * F.Vt ≈ A
true
```

Colmat 専用の行列型も、計算のための専用関数もありません。Colmat が変えるのは、
`LinearAlgebra` の裏で BLAS・LAPACK のルーチンを実行するライブラリです。

## Colmat の概要

| 項目 | 内容 |
|---|---|
| 要素型 | `Float32`、`Float64`、`ComplexF32`、`ComplexF64` |
| 整数インターフェース | LP64 と ILP64。両方を同時に登録します |
| 登録するルーチン | Fortran BLAS・LAPACK、CBLAS、LAPACKE を合わせて、整数インターフェースごとに 3,116 シンボル |
| Colmat が提供しないルーチン | それまで担当していたライブラリ（通常は Julia 同梱の OpenBLAS）がそのまま実行します |
| 切り替えの範囲 | Julia プロセス全体 |
| Julia の公開 API | 設定用の 4 関数: `load_backend`、`backend_library`、`get_num_threads`、`set_num_threads` |
| 必要な環境 | Julia 1.13。ビルドには Git と Rust ツールチェーン（1.89 以降）が必要です |

## どこから読むか

**線型代数を使う立場で、何が変わるのかを知りたい場合**

1. [インストール](installation.md)と[はじめに](getting-started.md)
2. [線型代数ユーザー向けガイド](manual/linear-algebra.md): `LinearAlgebra` の呼び出しごとに、
   使われるルーチンと実行するライブラリを計算の種類別に示します。
3. [背景知識: BLAS・LAPACK・ABI・LBT](manual/concepts.md): ABI とは何か、Julia になぜ
   libblastrampoline が必要なのか、MKL.jl や AOCL.jl など他のバックエンドパッケージと
   Colmat の関係を説明します。
4. [Colmat を読み込むと何が起きるか](manual/loading.md): `using Colmat` が Julia セッションに
   与える影響を説明します。
5. [バックエンドとフォールバック](manual/backend.md)、[スレッド設定](manual/threading.md)、
   [トラブルシューティング](troubleshooting.md)

**Colmat.jl を開発する場合**

1. [開発の進め方](development.md): ビルド、固定している Rust ソース、ドキュメント
2. [アーキテクチャ](developer/architecture.md): 層構造とソースコードの対応
3. [Colmat を LBT に登録する仕組み](developer/loading.md): 初期化の手順とフォールバックの登録
4. [ルーチンの追加と変更](developer/adding-routines.md)と
   [テストと実行の検証記録](developer/testing.md)

**リファレンスが必要な場合**

- [公開 API](reference/api.md): 4 つの関数の仕様
- [LinearAlgebra API 対応表](reference/julia-api.md): Julia の呼び出し、ルーチン、実行するライブラリ
- [BLAS・LAPACK の対応範囲](reference/coverage.md): Colmat が提供するルーチン群
- [ネイティブ制御インターフェース](reference/native-abi.md): 共有ライブラリが持つ BLAS 以外のシンボル
- [ルーチン対応表と実行の検証記録](reference/evidence.md): シンボルごとの一覧

バージョン 0.2 で、以前のバインディング形式のパッケージから作り直しました。
[バージョン 0.2 の設計変更](migration.md)を参照してください。
