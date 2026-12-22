/**
 * UNIT TESTS — portable daily model-routing kit scaffold
 * (tools/model-routing-optimizer/scaffold.mjs).
 *
 * The kit is meant to be copied into other projects, so its scaffolder must:
 * write only inside <target>/docs/model-routing, substitute project/schedule
 * values, keep config valid JSON, and refuse overwrites without --force.
 */

import { afterEach, describe, expect, it } from 'vitest'
import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

const SCRIPT = resolve('tools/model-routing-optimizer/scaffold.mjs')
const dirs: string[] = []

function tempProject(): string {
  const d = mkdtempSync(join(tmpdir(), 'ztv-routing-scaffold-'))
  dirs.push(d)
  return d
}

afterEach(() => {
  while (dirs.length) rmSync(dirs.pop()!, { recursive: true, force: true })
})

describe('model-routing-optimizer scaffold', () => {
  it('writes optimizer, routing, log and valid config into target docs/model-routing', () => {
    const target = tempProject()
    execFileSync(process.execPath, [
      SCRIPT, '--target', target, '--project', 'Other Project',
      '--cron', '0 8 * * 1-5', '--tz', 'UTC',
    ], { encoding: 'utf8' })

    const out = join(target, 'docs', 'model-routing')
    expect(existsSync(join(out, 'OPTIMIZER.md'))).toBe(true)
    expect(existsSync(join(out, 'ROUTING.md'))).toBe(true)
    expect(existsSync(join(out, 'LOG.md'))).toBe(true)
    expect(existsSync(join(out, 'WINDOWS_SHELL.md'))).toBe(true)
    expect(existsSync(join(out, 'cmd.shell.example.jsonc'))).toBe(true)
    expect(readFileSync(join(out, 'ROUTING.md'), 'utf8')).toContain('Agent routing — Other Project')
    expect(readFileSync(join(out, 'WINDOWS_SHELL.md'), 'utf8')).toContain('faster Windows shell (cmd.exe) for Other Project')
    expect(readFileSync(join(out, 'cmd.shell.example.jsonc'), 'utf8')).toContain('"shell": "C:\\\\Windows\\\\System32\\\\cmd.exe"')
    expect(readFileSync(join(out, 'OPTIMIZER.md'), 'utf8')).toContain('docs/model-routing/config.json')
    const cfg = JSON.parse(readFileSync(join(out, 'config.json'), 'utf8'))
    expect(cfg.project).toBe('Other Project')
    expect(cfg.schedule).toEqual({ cron: '0 8 * * 1-5', tz: 'UTC' })
    expect(cfg.freeProvider).toBe('opencode')
    expect(cfg.fallbackProvider).toBe('opencode-go')
    // Nothing outside docs/model-routing was created.
    expect(existsSync(join(target, '.opencode'))).toBe(false)
  })

  it('refuses to overwrite existing files unless --force is passed', () => {
    const target = tempProject()
    const out = join(target, 'docs', 'model-routing')
    execFileSync(process.execPath, [SCRIPT, '--target', target, '--project', 'A'], { encoding: 'utf8' })
    writeFileSync(join(out, 'LOG.md'), 'custom log\n', 'utf8')

    const refused = spawnSync(process.execPath, [SCRIPT, '--target', target, '--project', 'B'], { encoding: 'utf8' })
    expect(refused.status).toBe(1)
    expect(refused.stderr).toContain('refusing to overwrite')
    expect(readFileSync(join(out, 'LOG.md'), 'utf8')).toBe('custom log\n')
    expect(JSON.parse(readFileSync(join(out, 'config.json'), 'utf8')).project).toBe('A')

    execFileSync(process.execPath, [SCRIPT, '--target', target, '--project', 'B', '--force'], { encoding: 'utf8' })
    expect(readFileSync(join(out, 'LOG.md'), 'utf8')).not.toBe('custom log\n')
    expect(JSON.parse(readFileSync(join(out, 'config.json'), 'utf8')).project).toBe('B')
  })

  it('--print-prompt emits the project-scoped automation prompt without writing', () => {
    const target = tempProject()
    const out = execFileSync(process.execPath, [SCRIPT, '--target', target, '--project', 'Proj', '--print-prompt'], { encoding: 'utf8' })
    expect(out).toContain('Daily model-fit review for Proj.')
    expect(out).toContain('docs/model-routing/OPTIMIZER.md')
    expect(out).toContain('Never enter payment details')
    expect(existsSync(join(target, 'docs'))).toBe(false)
  })

  it('rejects a missing target directory', () => {
    const missing = join(tempProject(), 'no-such-dir')
    const r = spawnSync(process.execPath, [SCRIPT, '--target', missing], { encoding: 'utf8' })
    expect(r.status).toBe(2)
    expect(r.stderr).toContain('target is not an existing directory')
  })
})
