# はじめに

[インストール](installation.md)の手順でビルドし、新しい Julia プロセスで例を実行します。

## 通常の配列で計算する

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [1.0 2; 3 4]; B = [2.0 1; 1 3];

julia> A * B == [4.0 7; 10 15]
true

julia> C = zeros(2, 2); mul!(C, A, B); C == A * B
true

julia> x = [2.0, 3.0]; A * x == [8.0, 18.0]
true

julia> dot(x, x) == 13.0
true
```

引数と結果には通常の `Matrix` や `Vector` を使います。配列のメモリは Julia が管理します。
上の 2×2 の例のような小さな行列積には、Julia が専用の計算経路を持っています。

## 呼び出し先を確認する

`BLAS.get_config()` で読み込み済みのライブラリを確認できます。
倍精度の GEMM など、特定のルーチンの呼び出し先を調べる方法は
[Colmat を読み込むと何が起きるか](manual/loading.md)を参照してください。

## LAPACK を使う演算

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [4.0 1; 1 3]; b = [1.0, 2.0];

julia> A * (A \ b) ≈ b
true

julia> F = svd(A); F.U * Diagonal(F.S) * F.Vt ≈ A
true
```

これらの LU と SVD のドライバーは、LAPACK ABI を通じて colmat-rs の分解や求解を呼び出します。
詳細は[バックエンドとフォールバック](manual/backend.md)を参照してください。
