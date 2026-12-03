# Colmat.jl のドキュメント

Colmat は、Rust の colmat を利用する Julia の BLAS・LAPACK バックエンドです。
`using Colmat` で libblastrampoline（LBT）に呼び出し先を登録し、通常の Julia 配列と
`LinearAlgebra` の API から計算できます。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [4.0 1; 1 3]; B = [2.0 0; 0 2];

julia> A * B == [8.0 2; 2 6]
true

julia> C = similar(A); mul!(C, A, B); C == A * B
true
```

## ガイド

- [インストール](installation.md)・[はじめに](getting-started.md)
- [Colmat を読み込むと何が起きるか](manual/loading.md)・[スレッド設定](manual/threading.md)
- [開発手順](development.md)・[Colmat を LBT に登録する仕組み](developer/loading.md)
- [BLAS の対応範囲](reference/coverage.md)・[公開 API](reference/api.md)・[検証記録](reference/evidence.md)
- [トラブルシューティング](troubleshooting.md)・[バージョン 0.2 の設計変更](migration.md)

## 対応する計算

要素型は `Float32`、`Float64`、`ComplexF32`、`ComplexF64`、整数 ABI は LP64 と ILP64 に対応します。
GEMM や GEMV、行列積を利用する一部の Level 3 演算では Rust の colmat を実行します。
一部のベクトル演算や三角行列の求解は、Colmat.jl の Rust 互換層で実行します。

LAPACK では LU、SVD、QR、Cholesky、固有値分解、Schur 分解のルーチンを提供します。
一般化固有値問題や一般化 Schur 分解のルーチンも含まれます。
対応範囲はルーチンとオプションによって異なります。
[バックエンドとフォールバック](manual/backend.md)で呼び出し先の選択を説明します。
