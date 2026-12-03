# 公開 API

行列演算には Base と `LinearAlgebra` を使います。
Colmat の設定関数は `Colmat.` を付けて呼び出します。

| 関数 | 用途 |
|---|---|
| `Colmat.load_backend(; verbose=false)` | Colmat が提供する BLAS・LAPACK の転送先を LBT に再登録する |
| `Colmat.backend_library()` | BLAS 共有ライブラリの絶対パスを取得する |
| `Colmat.get_num_threads()` | Colmat に設定された並列幅を取得する |
| `Colmat.set_num_threads(n)` | Colmat の並列処理に使う並列幅を設定する |

初回の読み込み時に `load_backend()` が実行されます。
[バックエンドとフォールバック](../manual/backend.md)および[スレッド設定](../manual/threading.md)も参照してください。
各関数の docstring は[英語の公開 API リファレンス](../../en/reference/api.md)で参照できます。
