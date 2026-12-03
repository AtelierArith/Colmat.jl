# バージョン 0.2 の設計変更

バージョン 0.2 で、Colmat.jl は Rust の行列型に対する Julia バインディングから、
BLAS・LAPACK バックエンドへと変わりました。0.1 との後方互換性はありません。

## 変更点

| 0.1 | 0.2 以降 |
|---|---|
| `FaerMatrix`・`FaerVector` を作る | 通常の `Matrix`・`Vector` を使う |
| 専用の型に対して積や `mul!` を呼ぶ | 通常の配列に対して、同じ Base・`LinearAlgebra` の関数を使う |
| 専用の分解関数 | `LinearAlgebra` の `lu`、`qr`、`cholesky`、`svd`、`eigen`、`schur` |
| `FaerTeam` を指定して積を計算する | `BLAS.set_num_threads` または `Colmat.set_num_threads` |
| `close`・`with_resource` で Rust のハンドルを解放する | 解放するものはない。配列は Julia が所有する |
| RustCall で生成したバインディング | BLAS・LAPACK の ABI を持つ共有ライブラリ。Cargo でビルドする |
| 疎行列、反復法、NPY の関数 | Colmat の対象外。用途ごとに Julia のパッケージを選ぶ |

現在のパッケージの公開関数は 4 つで、すべて設定用です。[公開 API](reference/api.md)を参照してください。

## 古い資料

以前の設計に属していた機能一覧、Issue #1 の計画、再現コードは、現在のドキュメントには含まれていません。
これらは Git の履歴に残っており、設計変更の直前のコミット
`ced1e13bf765f18b44e92317bc053b8e212fed4e` で参照できます。

```sh
git show ced1e13bf765f18b44e92317bc053b8e212fed4e:docs/implementation-status.md
git ls-tree -r --name-only ced1e13bf765f18b44e92317bc053b8e212fed4e docs/reproducers
```

これらの記録にあるテスト数や依存リビジョンは、以前の実装に関するものです。
現在の対応範囲を示すものとして使わないでください。
