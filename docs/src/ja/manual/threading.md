# スレッド設定

## Colmat とフォールバック先をまとめて設定する

```julia
using Colmat, LinearAlgebra
BLAS.set_num_threads(2)
```

Colmat はスレッド数の設定関数を LBT に登録します。
このため標準の `BLAS.set_num_threads` は、Colmat と、スレッド設定に対応する読み込み済みのライブラリを設定します。

## Colmat だけ設定する

```jldoctest
julia> using Colmat

julia> saved = Colmat.get_num_threads();

julia> Colmat.set_num_threads(2); Colmat.get_num_threads()
2

julia> Colmat.set_num_threads(saved)
```

Colmat の初期値は、最初の読み込み時に `BLAS.get_num_threads()` で取得した値です。
`Colmat.set_num_threads(n)` は `1:typemax(Cint)` の範囲の整数を受け付け、範囲外なら `ArgumentError` を送出します。

`Colmat.get_num_threads()` は Colmat 自身の設定値を返します。
`BLAS.get_num_threads()` は、読み込み済みのバックエンドが報告するスレッド数のうち、
最大の値を LBT 経由で返します。Colmat だけを設定した場合でも、この最大値は変わることがあります。

```julia
BLAS.set_num_threads(2)   # Colmat と OpenBLAS をどちらも 2 にする
Colmat.set_num_threads(3) # BLAS.get_num_threads() は 3 を返す
Colmat.set_num_threads(1) # BLAS.get_num_threads() は OpenBLAS の 2 を返す
```

## 並列幅とスレッドプール

設定値は、Colmat がスレッドチームを使う演算に参加するスレッド数の上限です。
呼び出し元のスレッドも含みます。十分に大きい行列積や、LU・Cholesky・SVD のネイティブ処理などが
この設定を使います。演算の種類と入力サイズに応じて、小規模な計算の多くは逐次実行されます。

呼び出し元の OS スレッドごとに、必要になった時点でスレッドチームを作り、次の呼び出しにも使います。
設定値が変更されていれば、そのスレッドで次に並列計算に入るときにチームを作り直します。
幅が 1 の場合や、プールの作成またはスレッドの確保に失敗した場合は逐次実行します。

複数の Julia スレッドが同時に行列積を呼ぶと、それぞれが独自にスレッドを確保します。
Julia 側の並列化と組み合わせる場合は、呼び出し元ごとの並列幅を考慮してください。
設定変更は進行中の計算には適用されません。
