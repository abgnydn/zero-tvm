/**
 * E2E TEST — Llama-3.2-1B (?model=llama32) chat page
 *
 * Same waiting contract as the Qwen suites: a .msg.ai appears with text, and
 * end-of-generation re-shows #btn (the stop-id assertion — <|eot_id|> must
 * actually terminate the decode loop). First Llama on the engine: llama3
 * header template, llama3-scaled RoPE table, MLX-affine unfused composition.
 *
 * GATED on the local weight mirror (~700 MB):
 *   hf download mlx-community/Llama-3.2-1B-Instruct-4bit \
 *       --local-dir .weights-local/Llama-3.2-1B-Instruct-4bit
 */

import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import type { Page } from 'puppeteer'
import { afterAll, beforeAll, describe, expect, test } from 'vitest'
import { bootAndWaitReady, newPage, startHarness, stopHarness } from './harness.js'

const BRANCH_PROMPT = 'Count from 1 to 30, one number per line.'

/** Reset the persisted conversation so restored history from earlier runs
 *  cannot lengthen the prompt (and prefill time) under test. */
async function resetConversation(page: Page): Promise<void> {
  await page.type('#inp', '/new')
  await page.click('#btn')
  await page.waitForFunction(
    () => {
      const inp = document.getElementById('inp') as HTMLTextAreaElement | null
      return document.querySelectorAll('.msg').length === 0
        && !!inp && !inp.disabled && inp.value === ''
    },
    { timeout: 10_000, polling: 50 },
  )
}

/** Wait until the newest AI message is finished (Regenerate action present and
 *  the composer's send button back). */
async function waitReplyFinished(page: Page): Promise<void> {
  await page.waitForFunction(
    () => {
      const ais = [...document.querySelectorAll('.msg.ai')]
      const last = ais[ais.length - 1]
      const hasRegen = !!last && [...last.querySelectorAll('.actions button')]
        .some((b) => b.textContent?.includes('Regenerate'))
      const send = document.getElementById('btn') as HTMLButtonElement | null
      return hasRegen && !!send && !send.hidden
    },
    { timeout: GEN_TIMEOUT_MS, polling: 100 },
  )
}

async function lastReplyText(page: Page): Promise<string> {
  return page.$$eval('.msg.ai', (els) => {
    const body = els[els.length - 1]?.querySelector('.body') as HTMLElement | null
    return body?.innerText ?? ''
  })
}

async function clickRegenerate(page: Page): Promise<void> {
  await page.evaluate(() => {
    const ais = [...document.querySelectorAll('.msg.ai')]
    const last = ais[ais.length - 1]
    const btn = [...(last?.querySelectorAll('.actions button') ?? [])]
      .find((b) => b.textContent?.includes('Regenerate')) as HTMLButtonElement | undefined
    if (!btn) throw new Error('Regenerate button not found')
    btn.click()
  })
}

const MIRROR = resolve(process.cwd(), '.weights-local/Llama-3.2-1B-Instruct-4bit')
const HAVE_LLAMA = existsSync(resolve(MIRROR, 'model.safetensors.index.json'))

if (!HAVE_LLAMA) {
  // eslint-disable-next-line no-console
  console.warn(
    '\n[llama32 e2e] SKIPPING — Llama-3.2-1B local mirror not found at\n' +
      `  ${MIRROR}\n` +
      '  Prime it with: hf download mlx-community/Llama-3.2-1B-Instruct-4bit --local-dir .weights-local/Llama-3.2-1B-Instruct-4bit\n',
  )
}

// First run copies ~700 MB from the local mirror into OPFS; cached after.
const BOOT_TIMEOUT_MS = 10 * 60 * 1000
const GEN_TIMEOUT_MS = 120 * 1000

describe.skipIf(!HAVE_LLAMA)('llama-3.2-1b (?model=llama32)', () => {
  beforeAll(async () => {
    await startHarness()
  }, 60_000)

  afterAll(async () => {
    await stopHarness()
  })

  test('chat boots, generates a reply, and stops cleanly', async () => {
    const page = await newPage('/zero-tvm.html?model=llama32')
    await bootAndWaitReady(page, BOOT_TIMEOUT_MS)

    await page.type('#inp', 'What is the capital of France? Answer in one short sentence.')
    await page.click('#btn')

    await page.waitForFunction(
      () => {
        const ais = document.querySelectorAll('.msg.ai')
        const last = ais[ais.length - 1]
        return !!last && (last.textContent?.length ?? 0) > 0
      },
      { timeout: GEN_TIMEOUT_MS, polling: 30 },
    )

    // End-of-generation signal: the composer re-shows #btn. This is the
    // stop-behavior assertion — <|eot_id|> (128009) must terminate the decode
    // loop well before the 500-token cap.
    await page.waitForFunction(
      () => !(document.getElementById('btn') as HTMLButtonElement).hidden,
      { timeout: GEN_TIMEOUT_MS, polling: 100 },
    )

    const aiText = await page.$eval('.msg.ai:last-of-type', (el) => el.textContent || '')
    console.log(`[llama32 chat] reply: ${JSON.stringify(aiText.slice(0, 80))}`)
    expect(aiText.length).toBeGreaterThan(5)
    expect(aiText.toLowerCase()).toContain('paris')
    // Stop/header tokens are control ids, never surfaced as text.
    expect(aiText).not.toContain('<|eot_id|>')
    expect(aiText).not.toContain('<|start_header_id|>')

    await page.close()
  })

  test('regenerate retains the discarded reply as a resident branch (autoBranch default on)', async () => {
    const page = await newPage('/zero-tvm.html?model=llama32')
    const logs: string[] = []
    page.on('console', (m) => logs.push(m.text()))
    await bootAndWaitReady(page, BOOT_TIMEOUT_MS)
    await resetConversation(page)
    logs.length = 0

    await page.type('#inp', BRANCH_PROMPT)
    await page.click('#btn')
    await waitReplyFinished(page)
    const first = await lastReplyText(page)
    // The warmup record was cleared: the first real turn must not retain the
    // throwaway "Hi." prompt as an auto branch.
    expect(logs.filter((l) => l.includes('auto-branch'))).toEqual([])

    logs.length = 0
    await clickRegenerate(page)
    await waitReplyFinished(page)
    const second = await lastReplyText(page)

    // The prompt is a prefix of the absorbed prompt+reply; regenerating it
    // overwrites a >page suffix, so autoBranch captures auto:1 and re-attaches
    // the page-aligned prefix. Greedy decode must still reproduce the reply.
    expect(logs.some((l) => /\[engine\] auto-branch \(retain-discarded\).*captured auto:1/.test(l)),
      `auto-branch log missing after regenerate:\n${logs.join('\n')}`).toBe(true)
    expect(first.length).toBeGreaterThan(0)
    expect(second).toBe(first)
    await page.close()
  })

  test('?branch=0 opts out of automatic branch retention', async () => {
    const page = await newPage('/zero-tvm.html?model=llama32&branch=0')
    const logs: string[] = []
    page.on('console', (m) => logs.push(m.text()))
    await bootAndWaitReady(page, BOOT_TIMEOUT_MS)
    await resetConversation(page)
    logs.length = 0

    await page.type('#inp', BRANCH_PROMPT)
    await page.click('#btn')
    await waitReplyFinished(page)
    const first = await lastReplyText(page)

    await clickRegenerate(page)
    await waitReplyFinished(page)
    const second = await lastReplyText(page)

    expect(logs.some((l) => l.includes('auto-branch')),
      `auto-branch log appeared despite ?branch=0:\n${logs.join('\n')}`).toBe(false)
    expect(first.length).toBeGreaterThan(0)
    expect(second).toBe(first)
    await page.close()
  })
})
