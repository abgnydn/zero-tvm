#!/usr/bin/env node
// RENDER STATIC MASCOT PORTRAITS
//
// The live mascot is a raymarched WGSL SDF (up to 92 march steps per pixel +
// 6-tap normals). That is a fine desktop flourish, but on phones it is the
// heaviest thing on the landing page and it is purely decorative. Phones,
// tablets and prefers-reduced-motion therefore show pre-rendered portraits of
// the same characters instead — no WebGPU adapter/device request, no shader
// compile, no continuous loop, and no roster snapshot reads on load.
//
// This script renders every SHIPPED_MODELS spec with the REAL mascot shader in
// headless Chrome and writes:
//   public/mascots/<spec.id>.webp          500x600 stage portrait
//   public/mascots/thumbs/<spec.id>.webp   144x144 roster face
//
// Run after adding/changing a model (spec ids are unique in the registry):
//   set PATH=...\node-v26.15.1-win-x64;%PATH% && node scripts/render-mascots.mjs
//
// Requirements: Chrome with the WebGPU flags used by the e2e harness. Set
// PUPPETEER_EXECUTABLE_PATH if system Chrome is elsewhere.

import { spawn } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'
import puppeteer from 'puppeteer'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const PORT = Number(process.env.VITE_PORT ?? 5298)
const BASE = `http://localhost:${PORT}`
const OUT = join(ROOT, 'public', 'mascots')
const CHROME = process.env.PUPPETEER_EXECUTABLE_PATH
  || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'

const vite = spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--port', String(PORT), '--strictPort', '--clearScreen', 'false'], {
  stdio: ['ignore', 'pipe', 'pipe'],
  cwd: ROOT,
  env: process.env,
})
let viteLog = ''
vite.stdout.on('data', (d) => { viteLog += d })
vite.stderr.on('data', (d) => { viteLog += d })

async function waitFor(url, ms = 30000) {
  const t0 = Date.now()
  while (Date.now() - t0 < ms) {
    try { const r = await fetch(url); if (r.ok) return } catch {}
    await sleep(200)
  }
  throw new Error('vite not ready: ' + viteLog.slice(-800))
}

let browser
try {
  await waitFor(BASE + '/')
  browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: 'new',
    args: [
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan,WebGPU',
      '--use-angle=d3d11',
      '--ignore-gpu-blocklist',
      '--no-sandbox',
    ],
    defaultViewport: { width: 800, height: 600, deviceScaleFactor: 2 },
  })
  const page = await browser.newPage()
  // Static text URL gives us the Vite origin without loading the landing page.
  await page.goto(BASE + '/robots.txt', { waitUntil: 'domcontentloaded', timeout: 30000 })
  const rendered = await page.evaluate(async () => {
    const [{ SHIPPED_MODELS }, { mountMascot }] = await Promise.all([
      import('/src/zero-tvm/model-registry.ts'),
      import('/src/mascot.ts'),
    ])
    const canvas = document.createElement('canvas')
    canvas.style.cssText = 'position:fixed;left:-9999px;top:0;width:250px;height:300px'
    document.body.appendChild(canvas)
    const m = await mountMascot(canvas, SHIPPED_MODELS[0].spec, { animate: false, maxDpr: 2 })
    if (!m) throw new Error('WebGPU unavailable in Chrome; check the launch flags / executable path')
    const out = []
    for (const { param, spec } of SHIPPED_MODELS) {
      m.setSpec(spec, false, 0)
      const png = await m.snapshot(true)
      const img = new Image()
      img.src = png
      await img.decode()
      const encode = (w, h) => {
        const c = document.createElement('canvas')
        c.width = w
        c.height = h
        const ctx = c.getContext('2d')
        ctx.imageSmoothingEnabled = true
        ctx.imageSmoothingQuality = 'high'
        ctx.drawImage(img, 0, 0, w, h)
        return c.toDataURL('image/webp', 0.9)
      }
      out.push({
        id: spec.id,
        param,
        width: canvas.width,
        height: canvas.height,
        stage: encode(500, 600),
        thumb: encode(144, 144),
      })
    }
    m.destroy()
    canvas.remove()
    return out
  })
  await page.close()

  mkdirSync(join(OUT, 'thumbs'), { recursive: true })
  let bytes = 0
  for (const item of rendered) {
    const decode = (dataUrl, mime) => {
      const prefix = `data:${mime};base64,`
      if (!dataUrl.startsWith(prefix)) throw new Error(`${item.id}: unexpected data URL prefix`)
      return Buffer.from(dataUrl.slice(prefix.length), 'base64')
    }
    const stage = decode(item.stage, 'image/webp')
    const thumb = decode(item.thumb, 'image/webp')
    for (const [buf, label] of [[stage, `${item.id}.webp`], [thumb, `thumbs/${item.id}.webp`]]) {
      if (buf.subarray(0, 4).toString('ascii') !== 'RIFF' || buf.subarray(8, 12).toString('ascii') !== 'WEBP') {
        throw new Error(`${label}: not a WebP file`)
      }
    }
    writeFileSync(join(OUT, `${item.id}.webp`), stage)
    writeFileSync(join(OUT, 'thumbs', `${item.id}.webp`), thumb)
    bytes += stage.length + thumb.length
    console.log(`  ${item.id.padEnd(14)} param=${(item.param || '(default)').padEnd(10)} source=${item.width}x${item.height} stage=${(stage.length / 1024).toFixed(1)}KB thumb=${(thumb.length / 1024).toFixed(1)}KB`)
  }
  console.log(`rendered ${rendered.length} specs -> public/mascots (${(bytes / 1024).toFixed(1)}KB total)`)
} finally {
  await browser?.close().catch(() => {})
  vite.kill('SIGTERM')
  await sleep(300)
  if (!vite.killed) vite.kill('SIGKILL')
}
