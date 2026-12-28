// Search engines were treating the Hugging Face Space mirror of /docs.html as
// the canonical copy: the Space serves a byte-identical duplicate of the built
// page (static hosting, no pretty URLs) and the apex site declared no canonical
// on docs, zero-tvm or validate. Cloudflare Pages serves those pages at
// extensionless URLs and 308-redirects `.html` to them, so the canonical each
// public page declares must be the absolute apex, extensionless URL — and
// og:url and sitemap.xml must say the same thing.
//
// Everything else stays `.html`: the HF static Space has no pretty-URL rewrite,
// and chat links carry `?model=` flags and `#` fragments a path rewrite must
// never swallow. share.html and agent-host.html stay noindex and out of the
// sitemap.

import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const ROOT = join(import.meta.dirname, '../..')

/** Public, indexable pages and the one absolute apex canonical each declares. */
const PUBLIC_PAGES = [
  { file: 'index.html', path: '/', canonical: 'https://zerotvm.com/' },
  { file: 'docs.html', path: '/docs', canonical: 'https://zerotvm.com/docs' },
  { file: 'zero-tvm.html', path: '/zero-tvm', canonical: 'https://zerotvm.com/zero-tvm' },
  { file: 'benchmarks.html', path: '/benchmarks', canonical: 'https://zerotvm.com/benchmarks' },
  { file: 'validate.html', path: '/validate', canonical: 'https://zerotvm.com/validate' },
] as const

/** Not public destinations: noindex and absent from sitemap/canonical set. */
const NOINDEX_PAGES = ['share.html', 'agent-host.html'] as const

const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8')
const headOf = (html: string): string => html.slice(0, html.indexOf('</head>'))

function attr(tag: string, name: string): string | null {
  const m = new RegExp(`\\b${name}\\s*=\\s*"([^"]*)"`, 'i').exec(tag)
  return m ? m[1] : null
}

function linkTags(html: string, rel: string): string[] {
  return [...html.matchAll(/<link\b[^>]*>/gi)]
    .map((m) => m[0])
    .filter((tag) => attr(tag, 'rel') === rel)
}

function metaTags(html: string, key: 'name' | 'property', value: string): string[] {
  return [...html.matchAll(/<meta\b[^>]*>/gi)]
    .map((m) => m[0])
    .filter((tag) => attr(tag, key) === value)
}

describe('SEO canonical, OG and sitemap consistency', () => {
  describe('public pages declare exactly one absolute apex canonical', () => {
    for (const { file, path, canonical } of PUBLIC_PAGES) {
      it(`${file} → ${canonical}`, () => {
        const head = headOf(read(file))
        const canon = linkTags(head, 'canonical')
        expect(canon, `${file} must carry exactly one <link rel="canonical"> in <head>`).toHaveLength(1)
        expect(attr(canon[0], 'href')).toBe(canonical)

        // Absolute apex only: no .html duplicate, no www, no query/fragment.
        const href = attr(canon[0], 'href')!
        expect(href.startsWith('https://zerotvm.com/')).toBe(true)
        expect(href).not.toMatch(/\.html(?:$|[?#])/)
        expect(href).not.toMatch(/[?#]/)
        expect(path).toBe(new URL(href).pathname)

        // og:url is the same URL as the canonical (shares and index agree).
        const og = metaTags(head, 'property', 'og:url')
        expect(og, `${file} must carry exactly one og:url`).toHaveLength(1)
        expect(attr(og[0], 'content')).toBe(canonical)

        // Public pages must stay indexable.
        const robots = metaTags(head, 'name', 'robots').map((t) => attr(t, 'content') ?? '')
        expect(robots.some((c) => /noindex/i.test(c)), `${file} is public and must not be noindex`).toBe(false)
      })
    }
  })

  describe('noindex pages stay out of the index', () => {
    for (const file of NOINDEX_PAGES) {
      it(`${file} is noindex and declares no canonical`, () => {
        const head = headOf(read(file))
        const robots = metaTags(head, 'name', 'robots')
        expect(robots.length, `${file} must keep <meta name="robots" content="noindex">`).toBeGreaterThan(0)
        expect(robots.some((t) => /noindex/i.test(attr(t, 'content') ?? ''))).toBe(true)
        expect(linkTags(head, 'canonical'), `${file} is not a public canonical destination`).toHaveLength(0)
      })
    }
  })

  it('sitemap lists exactly the canonical apex URLs', () => {
    const xml = read('public/sitemap.xml')
    const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1].trim())
    expect(locs.slice().sort()).toEqual(PUBLIC_PAGES.map((p) => p.canonical).sort())
    for (const loc of locs) expect(loc, 'sitemap must not list .html duplicates').not.toMatch(/\.html$/)
  })

  it('redirect aliases target canonical paths and keep their fragments', () => {
    const lines = read('public/_redirects')
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0 && !l.startsWith('#'))
    expect(lines.length).toBeGreaterThan(0)
    const canonicalPaths = new Set<string>(PUBLIC_PAGES.map((p) => p.path))
    for (const line of lines) {
      const [from, to, code] = line.split(/\s+/)
      expect(code, `${from} must be a 301`).toBe('301')
      expect(to, `${from} must target an apex path, not .html`).not.toMatch(/\.html/)
      expect(to.startsWith('/')).toBe(true)
      const [path, fragment] = to.split('#')
      expect(canonicalPaths.has(path), `${from} → ${to} is not a canonical path`).toBe(true)
      if (from === '/shaders' || from === '/shaders.html') expect(fragment).toBe('shaders')
      if (from === '/webllm-bench' || from === '/webllm-bench.html') expect(fragment).toBe('vs-webllm')
    }
  })

  describe('links that must stay .html keep their flags and fragments', () => {
    it('Hugging Face Space README keeps .html links (static hosting has no rewrite)', () => {
      const readme = read('hf-space/README.md')
      for (const target of ['zero-tvm.html', 'share.html', 'validate.html', 'docs.html', 'agent-host.html']) {
        expect(readme, `hf-space/README.md lost link to ${target}`).toContain(`](./${target})`)
      }
    })

    it('internal site links keep .html, model flags and fragments', () => {
      const index = read('index.html')
      expect(index).toContain('href="docs.html#vs-webllm"')
      expect(index).toContain('href="zero-tvm.html"')
      expect(index).toContain('href="validate.html"')
      expect(index).toContain('href="share.html"')
      // No-JS room instructions preserve ?model= and #room fragments verbatim.
      expect(index).toContain('share.html?model=&lt;model&gt;&amp;layers=0-k')
      expect(index).toContain('share.html?model=&lt;model&gt;&amp;layers=k-N#&lt;room&gt;')
      expect(read('share.html')).toContain('href="docs.html"')
      expect(read('docs.html')).toContain('href="zero-tvm.html"')
    })
  })
})
