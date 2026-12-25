// Built-output + direct-URL/alias smoke for the SEO canonical fix.
// Serves dist/ with Cloudflare Pages pretty-URL semantics + dist/_redirects
// and checks canonical, og:url, sitemap and noindex over real HTTP requests.
// No browser, no model download.
//
//   npm run build && node scripts/seo-smoke.mjs [dist]
import { createServer } from 'node:http'
import { existsSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'

const DIST = process.argv[2] ?? 'dist'
if (!existsSync(join(DIST, 'index.html'))) {
  console.error(`missing ${DIST}/index.html — run npm run build first`)
  process.exit(2)
}

const CANON = {
  '/': 'https://zerotvm.com/',
  '/docs': 'https://zerotvm.com/docs',
  '/zero-tvm': 'https://zerotvm.com/zero-tvm',
  '/validate': 'https://zerotvm.com/validate',
}

const redirects = new Map()
for (const line of readFileSync(join(DIST, '_redirects'), 'utf8').split(/\r?\n/)) {
  const t = line.trim()
  if (!t || t.startsWith('#')) continue
  const [from, to, code] = t.split(/\s+/)
  redirects.set(from, { to, code: Number(code) })
}

const server = createServer((req, res) => {
  const p = new URL(req.url, 'http://localhost').pathname
  const redirect = redirects.get(p)
  if (redirect) {
    res.writeHead(redirect.code, { Location: redirect.to })
    res.end()
    return
  }
  // CF Pages pretty URLs: /docs → docs.html, /docs.html → 308 /docs.
  if (p.endsWith('.html') && p !== '/404.html' && existsSync(join(DIST, p.slice(1)))) {
    const clean = p === '/index.html' ? '/' : p.slice(0, -5)
    res.writeHead(308, { Location: clean })
    res.end()
    return
  }
  for (const c of [p === '/' ? 'index.html' : p.slice(1), `${p.slice(1)}.html`]) {
    const file = join(DIST, c)
    if (existsSync(file) && statSync(file).isFile()) {
      const type = c.endsWith('.xml') ? 'application/xml' : c.endsWith('.html') ? 'text/html; charset=utf-8' : 'application/octet-stream'
      res.writeHead(200, { 'Content-Type': type })
      res.end(readFileSync(file))
      return
    }
  }
  res.writeHead(404, { 'Content-Type': 'text/plain' })
  res.end('not found')
})

await new Promise((r) => server.listen(0, '127.0.0.1', r))
const base = `http://127.0.0.1:${server.address().port}`
let failures = 0
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ` — ${detail}` : ''}`)
  if (!ok) failures++
}
const get = (path) => fetch(base + path, { redirect: 'manual' })

for (const [path, canonical] of Object.entries(CANON)) {
  const r = await get(path)
  const html = await r.text()
  check(`direct ${path} → 200`, r.status === 200, `status ${r.status}`)
  const canonicalTags = [...html.matchAll(/<link\b[^>]*rel="canonical"[^>]*>/gi)]
  check(`${path} exactly one canonical`, canonicalTags.length === 1, `count ${canonicalTags.length}`)
  check(`${path} canonical = ${canonical}`, canonicalTags.some((m) => m[0].includes(`href="${canonical}"`)))
  const og = [...html.matchAll(/<meta\b[^>]*property="og:url"[^>]*>/gi)]
  check(`${path} og:url = canonical`, og.length === 1 && og[0][0].includes(`content="${canonical}"`))
  check(`${path} indexable (no noindex)`, !/<meta\b[^>]*name="robots"[^>]*noindex/i.test(html))

  const aliasPath = path === '/' ? '/index.html' : `${path}.html`
  const a = await get(aliasPath)
  const loc = a.headers.get('location')
  check(`${aliasPath} → 308 ${path}`, a.status === 308 && loc === path, `status ${a.status}, location ${loc}`)
  if (loc) {
    const followed = await get(loc)
    const fh = await followed.text()
    check(`${aliasPath} followed → 200 with same canonical`, followed.status === 200 && fh.includes(`href="${canonical}"`))
  }
  if (path === '/zero-tvm' || path === '/docs') {
    const flagged = await get(`${path}?model=qwen3#vs-webllm`)
    const fhtml = await flagged.text()
    check(`${path}?model=qwen3#frag serves 200, canonical unchanged`, flagged.status === 200 && fhtml.includes(`href="${canonical}"`))
  }
}

for (const p of ['/share', '/agent-host']) {
  const r = await get(p)
  const html = await r.text()
  const noCanon = !/<link\b[^>]*rel="canonical"/i.test(html)
  check(`${p} 200 + noindex + no canonical`, r.status === 200 && /<meta\b[^>]*name="robots"[^>]*noindex/i.test(html) && noCanon, `status ${r.status}`)
  const alias = await get(`${p}.html`)
  check(`${p}.html → 308 ${p}`, alias.status === 308 && alias.headers.get('location') === p, `status ${alias.status}`)
}

const sitemapRes = await get('/sitemap.xml')
const sitemap = await sitemapRes.text()
const locs = [...sitemap.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1])
check('/sitemap.xml 200', sitemapRes.status === 200)
check('sitemap = four canonical URLs', JSON.stringify(locs.slice().sort()) === JSON.stringify(Object.values(CANON).sort()), locs.join(', '))
check('sitemap has no .html', !locs.some((l) => l.endsWith('.html')))

for (const from of ['/demo.html', '/architecture.html', '/shaders.html', '/dump.html', '/compiler-chat.html', '/webllm-bench.html']) {
  const r = await get(from)
  const expected = redirects.get(from)
  check(`alias ${from} → ${expected.code} ${expected.to}`, r.status === expected.code && r.headers.get('location') === expected.to, `status ${r.status}, location ${r.headers.get('location')}`)
  const target = expected.to.split('#')[0]
  const t = await get(target)
  check(`alias ${from} target ${target} → 200`, t.status === 200, `status ${t.status}`)
}

server.close()
console.log(failures === 0 ? '\nALL CHECKS PASSED' : `\n${failures} CHECK(S) FAILED`)
process.exit(failures === 0 ? 0 : 1)
