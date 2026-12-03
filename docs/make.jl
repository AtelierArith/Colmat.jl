using Documenter
using DocumenterVitepress

using Colmat

makedocs(;
    root=@__DIR__,
    sitename="Colmat.jl",
    authors="Satoshi Terasaki",
    format=DocumenterVitepress.MarkdownVitepress(;
        repo="github.com/AtelierArith/Colmat.jl",
        devbranch="main",
        devurl="dev",
        description="Colmat.jl manual for Julia users",
    ),
    modules=[Colmat],
    pages=[
        "index.md",
        "English" => [
            "Home" => "en/index.md",
            "User guide" => [
                "Installation" => "en/installation.md",
                "Getting started" => "en/getting-started.md",
                "Guide for linear algebra users" => "en/manual/linear-algebra.md",
                "Background: BLAS, LAPACK, ABI, and LBT" => "en/manual/concepts.md",
                "What happens when you load Colmat?" => "en/manual/loading.md",
                "Backends and fallbacks" => "en/manual/backend.md",
                "Thread settings" => "en/manual/threading.md",
                "Troubleshooting" => "en/troubleshooting.md",
                "0.2 redesign" => "en/migration.md",
            ],
            "Developer guide" => [
                "Development workflow" => "en/development.md",
                "Architecture" => "en/developer/architecture.md",
                "How Colmat registers with LBT" => "en/developer/loading.md",
                "Adding and changing routines" => "en/developer/adding-routines.md",
                "Tests and execution evidence" => "en/developer/testing.md",
            ],
            "Reference" => [
                "Public API" => "en/reference/api.md",
                "LinearAlgebra API mapping" => "en/reference/julia-api.md",
                "BLAS and LAPACK coverage" => "en/reference/coverage.md",
                "Native control interface" => "en/reference/native-abi.md",
                "Routine mapping and execution evidence" => "en/reference/evidence.md",
            ],
        ],
        "日本語" => [
            "ホーム" => "ja/index.md",
            "ユーザーガイド" => [
                "インストール" => "ja/installation.md",
                "はじめに" => "ja/getting-started.md",
                "線型代数ユーザー向けガイド" => "ja/manual/linear-algebra.md",
                "背景知識: BLAS・LAPACK・ABI・LBT" => "ja/manual/concepts.md",
                "Colmat を読み込むと何が起きるか" => "ja/manual/loading.md",
                "バックエンドとフォールバック" => "ja/manual/backend.md",
                "スレッド設定" => "ja/manual/threading.md",
                "トラブルシューティング" => "ja/troubleshooting.md",
                "バージョン 0.2 の設計変更" => "ja/migration.md",
            ],
            "開発者ガイド" => [
                "開発の進め方" => "ja/development.md",
                "アーキテクチャ" => "ja/developer/architecture.md",
                "Colmat を LBT に登録する仕組み" => "ja/developer/loading.md",
                "ルーチンの追加と変更" => "ja/developer/adding-routines.md",
                "テストと実行の検証記録" => "ja/developer/testing.md",
            ],
            "リファレンス" => [
                "公開 API" => "ja/reference/api.md",
                "LinearAlgebra API 対応表" => "ja/reference/julia-api.md",
                "BLAS・LAPACK の対応範囲" => "ja/reference/coverage.md",
                "ネイティブ制御インターフェース" => "ja/reference/native-abi.md",
                "ルーチン対応表と実行の検証記録" => "ja/reference/evidence.md",
            ],
        ],
        "Shared reports" => [
            "Full LBT routine mapping" => "reference/lbt-inventory.md",
            "Measured Julia API mapping" => "reference/support-matrix.md",
        ],
    ],
)

if "--deploy" in ARGS
    DocumenterVitepress.deploydocs(;
        repo="github.com/AtelierArith/Colmat.jl",
        target=joinpath(@__DIR__, "build"),
        devbranch="main",
        push_preview=false,
    )
end
