# バックエンドとフォールバック

## 呼び出し経路

```text
Julia の Matrix / Vector と LinearAlgebra
              ↓
      libblastrampoline
              ↓
      libcolmat_blas の ABI
              ↓
   Rust の colmat または Rust 互換層
```

LBT による呼び出しの転送は[Colmat を読み込むと何が起きるか](loading.md)、
初期化は[Colmat を LBT に登録する仕組み](../developer/loading.md)で説明します。

Rust 側は呼び出しの間だけ Julia の配列を借用します。配列の所有権は Julia にあり、
`mul!` などが更新する配列は Julia の API に従います。

## ルーチンごとの処理先

Colmat は `clear=false` で登録するため、提供するシンボルだけが更新され、
他の BLAS・LAPACK ルーチンには、整数 ABI ごとに設定済みの転送先が残ります。

| 呼び出し | 処理先 |
|---|---|
| 対応型の GEMM や GEMV | Colmat |
| Colmat が提供する LU、SVD、QR、Cholesky のエントリーポイント | Colmat。一部の特殊なオプションでは別の実装へ委譲 |
| Colmat にエントリーポイントがない BLAS・LAPACK ルーチン | その整数 ABI に設定済みの転送先 |
| 整数や `BigFloat` など、Colmat の BLAS 対象外の型 | Julia の型ごとの実装 |

フォールバック先の共有ライブラリ内部から BLAS を呼ぶ際に LBT を経由するかは、
そのライブラリのリンク設定によります。疎行列のソルバーは、各 Julia API が選択します。

## 切り替えの範囲と順序

切り替えは Julia プロセス全体に適用され、同じプロセスで LBT を経由するパッケージにも影響します。
後から読み込んだ別の BLAS バックエンドが転送先を変更した場合は、次の呼び出しで Colmat を再選択できます。

```julia
Colmat.load_backend()
```

この呼び出しでも、Colmat が提供しないルーチンには、その時点の転送先が残ります。
切り替えは BLAS・LAPACK の並行処理を始める前に済ませてください。
Colmat の設定用ロックが保護するのは、Colmat 自身の設定処理です。

## LAPACK の変換とオプション

Colmat は LU の最終置換を LAPACK の IPIV に変換し、SVD の V を VT に変換します。
LU と Cholesky は呼び出し元のバッファーで行列を分解できます。
多くのルーチンは `lwork=-1` などの LAPACK ワークスペース照会に対応します。
計算時には、互換層が内部ワークスペースを確保する場合があります。

GEEVX は `SENSE=N` を Colmat で実行し、`SENSE=E/V/B` の条件数推定は保存済みの実装に委譲します。
LP64 の実装が保存されていない場合は、整数を変換して保存済みの ILP64 実装を使います。
4 つの要素型すべてについて ILP64 の GEEVX が必要です。

GGEV、GGEV3、GEGV、および `BALANC=N/SENSE=N` の GGEVX は Colmat で実行します。
GGEVX のそれ以外のオプションは、保存済みの ILP64 実装に委譲します。
LP64 の呼び出しでは整数を変換します。初期化に必要な ILP64 実装がなければ、LBT を更新する前にエラーになります。
標準の 64 ビット Julia では OpenBLAS が必要な ILP64 LAPACK を提供します。
前提条件の詳細は[初期化の順序](../developer/loading.md)を参照してください。

SYEVR/HEEVR を Colmat で実行する場合、固有値全体を求めてから `RANGE=A/I/V` に従って結果を選びます。
`ABSTOL` が正の場合、Colmat での計算が失敗した場合、または区間の端点が丸められた固有値に近い場合は、
保存済みの ILP64 実装に処理を委譲することがあります。

ルーチンごとの実装や格納形式は[ルーチン対応表と実行の検証記録](../reference/evidence.md)を参照してください。
