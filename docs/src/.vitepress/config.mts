import { defineConfig } from 'vitepress'
import { tabsMarkdownPlugin } from 'vitepress-plugin-tabs'
import { mathjaxPlugin } from './mathjax-plugin'
import { juliaReplTransformer } from './julia-repl-transformer'
import footnote from "markdown-it-footnote";
import path from 'path'
import { cp, mkdir, writeFile } from 'node:fs/promises'

const mathjax = mathjaxPlugin()

function getBaseRepository(base: string): string {
  if (!base || base === '/') return '/';
  const parts = base.split('/').filter(Boolean);
  return parts.length > 0 ? `/${parts[0]}/` : '/';
}

const baseTemp = {
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS', // replaced at build time
}

// DocumenterVitepress supplies the groups in the order defined in docs/make.jl.
const navigation = {
  sidebar: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
}
const [, english, japanese, reports] = navigation.sidebar
english.items[0].link = '/en/'
japanese.items[0].link = '/ja/'

const movedPages = [
  'installation', 'getting-started', 'manual/backend', 'manual/threading',
  'reference/coverage', 'reference/api', 'troubleshooting', 'migration', 'development',
]

// Site-wide configuration
export default defineConfig({
  lang: 'en-US',
  locales: {
    en: { label: 'English', lang: 'en' },
    ja: {
      label: '日本語',
      lang: 'ja',
      description: 'Colmat.jl のユーザーガイドと開発者ガイド',
      themeConfig: {
        outline: { level: 'deep', label: 'このページの目次' },
        docFooter: { prev: '前のページ', next: '次のページ' },
        lastUpdated: { text: '最終更新' },
        sidebarMenuLabel: 'メニュー',
        returnToTopLabel: 'ページの先頭へ',
        langMenuLabel: '言語を切り替える',
        darkModeSwitchLabel: '外観',
        lightModeSwitchTitle: 'ライトモードに切り替える',
        darkModeSwitchTitle: 'ダークモードに切り替える',
        skipToContentLabel: '本文へ移動',
        editLink: {
          pattern: 'https://github.com/AtelierArith/Colmat.jl/edit/main/docs/src/:path',
          text: 'このページを編集'
        },
      },
    },
  },
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS', // replaced at build time
  title: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  description: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  lastUpdated: true,
  cleanUrls: true,
  outDir: 'REPLACE_ME_DOCUMENTER_VITEPRESS', // the output directory is decided at build time
  head: [
    ['link', { rel: 'icon', href: 'REPLACE_ME_DOCUMENTER_VITEPRESS_FAVICON' }],
    ['script', {src: `${getBaseRepository(baseTemp.base)}versions.js`}],
    // The custom domain is managed through deploy_url
    ['script', {src: `${baseTemp.base}siteinfo.js`}],
    // REPLACE_ME_DOCUMENTER_VITEPRESS_NOINDEX
  ],

  markdown: {
    component: { inlineTags: ['CitationPreview'] },
    codeTransformers: [juliaReplTransformer()],
    config(md) {
      md.use(tabsMarkdownPlugin);
      md.use(footnote);
      mathjax.markdownConfig(md);

      // DocumenterVitepress renders links to shared evidence as assets/…
      // Resolve them from the site root so VitePress adds the deployment base.
      const renderLink = md.renderer.rules.link_open!
      md.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
        const href = tokens[index].attrGet('href')
        if (href?.startsWith('assets/')) tokens[index].attrSet('href', '/' + href)
        return renderLink(tokens, index, options, env, renderer)
      }
    },
    theme: {
      light: "github-light",
      dark: "github-dark"
    },
  },
  vite: {
    plugins: [
      mathjax.vitePlugin,
    ],
    define: {
      __DEPLOY_ABSPATH__: JSON.stringify('REPLACE_ME_DOCUMENTER_VITEPRESS_DEPLOY_ABSPATH'),
    },
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '../components')
      }
    },
    optimizeDeps: {
      exclude: [
        '@nolebase/vitepress-plugin-enhanced-readabilities/client',
        'vitepress',
        '@nolebase/ui',
      ],
    },
    ssr: {
      noExternal: [
        // Dependencies that Vite must process
        '@nolebase/vitepress-plugin-enhanced-readabilities',
        '@nolebase/ui',
      ],
    },
  },
  async buildEnd({ srcDir, outDir, site }) {
    await cp(path.join(srcDir, 'assets'), path.join(outDir, 'assets'), { recursive: true })

    // Keep published URLs and their query strings and section anchors working.
    for (const page of movedPages) {
      const file = path.join(outDir, page + '.html')
      const target = site.base + 'en/' + page
      await mkdir(path.dirname(file), { recursive: true })
      await writeFile(file, `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Colmat.jl documentation has moved</title>
<link rel="canonical" href="${target}">
<script>location.replace(${JSON.stringify(target)} + location.search + location.hash)</script>
<a href="${target}">Continue to the English documentation</a>
</html>
`)
    }
  },
  themeConfig: {
    outline: { level: 'deep', label: 'On this page' },
    docFooter: { prev: 'Previous page', next: 'Next page' },
    lastUpdated: { text: 'Last updated' },
    sidebarMenuLabel: 'Menu',
    returnToTopLabel: 'Back to top',
    darkModeSwitchLabel: 'Appearance',
    lightModeSwitchTitle: 'Switch to light mode',
    darkModeSwitchTitle: 'Switch to dark mode',
    skipToContentLabel: 'Skip to content',
    logo: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    search: {
      provider: 'local',
      options: {
        detailedView: true,
        translations: {
          button: { buttonText: 'Search', buttonAriaLabel: 'Search the documentation' },
          modal: {
            noResultsText: 'No results found',
            resetButtonTitle: 'Reset the search',
            displayDetails: 'Display details',
            backButtonTitle: 'Close the search',
            footer: { selectText: 'Select', navigateText: 'Navigate', closeText: 'Close' }
          }
        },
        locales: {
          ja: {
            translations: {
              button: { buttonText: '検索', buttonAriaLabel: 'ドキュメントを検索' },
              modal: {
                noResultsText: '一致する結果がありません',
                resetButtonTitle: '検索をリセット',
                displayDetails: '詳細を表示',
                backButtonTitle: '検索を閉じる',
                footer: { selectText: '選択', navigateText: '移動', closeText: '閉じる' }
              },
            },
          },
        }
      }
    },
    nav: [{ component: 'VersionPicker' }],
    sidebar: {
      '/en/': english.items,
      '/ja/': japanese.items,
      '/reference/': [
        ...reports.items,
        { text: 'English guide', link: '/en/reference/evidence' },
        { text: '日本語ガイド', link: '/ja/reference/evidence' },
      ],
    },
    sidebarDrawer: 'REPLACE_ME_DOCUMENTER_VITEPRESS_SIDEBAR_DRAWER',
    editLink: {
      pattern: 'https://github.com/AtelierArith/Colmat.jl/edit/main/docs/src/:path',
      text: 'Edit this page'
    },
    socialLinks: [
      { icon: 'github', link: 'REPLACE_ME_DOCUMENTER_VITEPRESS' }
    ],
    footer: {
      message: 'Made with <a href="https://luxdl.github.io/DocumenterVitepress.jl/dev/" target="_blank"><strong>DocumenterVitepress.jl</strong></a><br>',
      copyright: `© ${new Date().getUTCFullYear()}.`
    }
  }
})
