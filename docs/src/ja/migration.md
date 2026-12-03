# バージョン 0.2 の設計変更

バージョン 0.2 では、Colmat を Julia と Rust のバインディングから BLAS バックエンドへ変更しました。
専用の配列型を使う旧 API は廃止されました。移行時は次の表を参照してください。

| 以前の使い方 | 現在の使い方 |
|---|---|
| `FaerMatrix` や `FaerVector` を作る | 通常の `Matrix` や `Vector` を使う |
| 専用型で乗算や `mul!` を呼び出す | 通常の配列に対して Base や `LinearAlgebra` の API を使う |
| `FaerTeam` を使って並列実行する | `BLAS.set_num_threads` または `Colmat.set_num_threads` を使う |
| `close` や `with_resource` で Rust のハンドルを解放する | Julia が通常の配列を所有・管理する |
| RustCall でバインディングを生成する | Cargo で BLAS ABI の共有ライブラリをビルドする |
| 専用の行列分解、疎行列、反復法、NPY の API を使う | 用途に応じて Julia 側の API を選ぶ |

通常の配列に対する LU、SVD、一般・自己随伴の固有値分解、Cholesky は、LAPACK ABI を通じて
colmat-rs に接続しています。詳しい範囲は[バックエンドとフォールバック](manual/backend.md)を参照してください。

## 旧版の資料

以前の機能一覧、Issue #1 の計画、RustCall や旧 API の再現コードは、設計変更前の
コミット `ced1e13bf765f18b44e92317bc053b8e212fed4e` から参照できます。

```sh
git show ced1e13bf765f18b44e92317bc053b8e212fed4e:docs/implementation-status.md
git ls-tree -r --name-only ced1e13bf765f18b44e92317bc053b8e212fed4e docs/reproducers
```

旧版のテスト件数や対応状況は、当時の実装に対する記録です。
