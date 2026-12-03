# スレッド設定

Colmat は独自のスレッド設定を持っており、これを「並列幅」と呼びます。1 回の Colmat の演算が
使ってよい参加者の最大数で、呼び出したスレッド自身を含みます。並列幅は、Julia の標準の
BLAS スレッド設定関数と連動します。

## 標準の方法

```julia
using Colmat, LinearAlgebra
BLAS.set_num_threads(4)
```

Colmat は読み込み時に、自分のスレッド設定関数を LBT に登録します。そのため
`BLAS.set_num_threads(n)` は、Colmat **と**、スレッド設定に対応した他の読み込み済みライブラリ
（フォールバックのルーチンを担当する OpenBLAS など）をまとめて設定します。この方法を推奨します。

## 初期値

最初の読み込み時に、Colmat はその時点で `BLAS.get_num_threads()` が返す値を採用します。
Colmat を読み込んだだけで、それまでのスレッド数が黙って増減することはありません。
その後に `Colmat.load_backend()` を呼んでも、Colmat の並列幅は変わりません。

## Colmat だけを設定する

```jldoctest
julia> using Colmat

julia> saved = Colmat.get_num_threads();

julia> Colmat.set_num_threads(2); Colmat.get_num_threads()
2

julia> Colmat.set_num_threads(saved)
```

`Colmat.set_num_threads(n)` は `1:typemax(Cint)` の整数を受け付け、それ以外では `ArgumentError` を
送出します。他のライブラリには影響しません。

```jldoctest
julia> using Colmat

julia> Colmat.set_num_threads(0)
ERROR: ArgumentError: thread count must be in 1:2147483647
[...]
```

## 値を読み取る

`Colmat.get_num_threads()` は Colmat の並列幅を返します。`BLAS.get_num_threads()` は
読み込み済みの全ライブラリに問い合わせ、最大の値を返します。そのため、両者は一致しないことがあります。

```julia
BLAS.set_num_threads(2)    # Colmat と OpenBLAS の両方が 2 になる
Colmat.set_num_threads(3)  # BLAS.get_num_threads() は 3 を返す
Colmat.set_num_threads(1)  # BLAS.get_num_threads() は OpenBLAS の 2 を返す
```

## Colmat による並列幅の使い方

- **小さな問題は逐次で実行します。** スレッドチームに入る処理には固定のコストがあるため、
  多くの演算に仕事量のしきい値があり、それ以下では並列幅に関係なく呼び出したスレッドで実行します。
  たとえば、実数の 64×64 行列どうしの積はしきい値以下で、128×128 の積は並列幅が 2 以上なら
  チームを使えます。しきい値は演算ごと（行列積、LU 分解、Cholesky 分解、三角行列の求解、QR 分解、SVD、
  固有値ソルバー）に調整しています。すべての演算にしきい値があるわけではなく、たとえば行列とベクトルの積は
  チームを直接要求します。
- **並列幅 1 では完全に逐次で実行します。** 以前の、より大きな設定で保持していたチームは、
  呼び出したスレッドが、チームを使いうる Colmat の演算を次に実行したときに解放します。
- **呼び出すスレッドごとに専用のチームを持ちます。** チームは、スレッドが最初に必要としたときに作り、
  以後の呼び出しのために保持します。並列幅が変わっていれば、そのスレッドの次の並列呼び出しで
  チームを作り直します。
- **チームを作れなくてもエラーにはなりません。** その場合、演算は逐次で実行します。
- **設定は、以後の呼び出しから有効になります。**

Colmat のワーカースレッドは、Rust のライブラリが管理する OS スレッドです。
Julia のスレッド（`Threads.nthreads()`）とは別のもので、システムのツールでは `colmat-blas-<i>` という
名前で表示されます。

## Julia のスレッドと組み合わせる

異なるスレッド上の複数の Julia タスクが同時に BLAS・LAPACK を呼ぶと、呼び出したスレッドごとに、
最大で並列幅ぶんの参加者を持つ専用のチームが使われます。呼び出し元が `Threads.nthreads()` 個あれば、
最大で `Threads.nthreads() × 並列幅` 個のスレッドが同時に動きます。外側のループを既に並列化している
場合は、スレッドの過剰な割り当てを避けるために並列幅を下げてください。

```julia
BLAS.set_num_threads(1)
Threads.@threads for i in 1:n
    results[i] = svdvals(matrices[i])
end
```

逆に、大きな分解を一度に 1 つだけ実行するなら、並列幅を、使いたいコア数に設定します。

## フォールバック先のルーチン

Colmat が登録していないルーチンや、Colmat が委譲するオプションは、それを実行するライブラリの
スレッド設定で動きます。`BLAS.set_num_threads` は設定をそろえます。
`Colmat.set_num_threads` が変更するのは Colmat だけです。
