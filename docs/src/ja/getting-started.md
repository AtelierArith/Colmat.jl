# はじめに

[インストール](installation.md)の手順でビルドしてから、新しい Julia プロセスを起動します。

## Colmat を読み込んで計算する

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

引数も結果も通常の `Matrix` と `Vector` で、メモリは Julia が管理します。
Colmat は呼び出しの間だけバッファーを借用します。

行列分解や求解も同じように使えます。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> A = [4.0 1; 1 3]; b = [1.0, 2.0];

julia> A * (A \ b) ≈ b
true

julia> F = svd(A); F.U * Diagonal(F.S) * F.Vt ≈ A
true

julia> E = eigen(Symmetric(A)); A * E.vectors ≈ E.vectors * Diagonal(E.values)
true
```

## Colmat がルーチンを実行していることを確認する

`BLAS.get_config()` は、libblastrampoline（LBT）に登録されているライブラリを一覧表示します。
LBT は、Julia が BLAS・LAPACK を呼び出すときに経由するライブラリです。
特定のルーチンを担当するライブラリを調べるには、そのシンボルの転送先を LBT に問い合わせます。
倍精度の行列積は `dgemm_`、LU 分解は `dgetrf_` です。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> uses_colmat(symbol) = realpath(BLAS.lbt_find_backing_library(symbol, interface).libname) == realpath(Colmat.backend_library());

julia> uses_colmat("dgemm_"), uses_colmat("dgetrf_")
(true, true)
```

通常は Julia の OpenBLAS も一覧に残ります。Colmat が提供しないルーチンを OpenBLAS が実行するためです。
詳しくは[Colmat を読み込むと何が起きるか](manual/loading.md)で説明します。

## スレッド数を設定する

`LinearAlgebra` の標準の関数を使います。Colmat と、読み込み済みの他のライブラリをまとめて設定します。

```julia
BLAS.set_num_threads(4)
```

Colmat がこの値をどう使うかは[スレッド設定](manual/threading.md)で説明します。

## 次に読むページ

- [線型代数ユーザー向けガイド](manual/linear-algebra.md): 計算の種類ごとに、実行するライブラリを示します。
- [バックエンドとフォールバック](manual/backend.md): Colmat 自身では処理しないルーチンやオプションの
  扱いを説明します。
- [公開 API](reference/api.md): 設定用の 4 関数の仕様です。
