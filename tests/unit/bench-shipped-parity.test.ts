// benchmarks.html CALLS ITS SHIPPED-MODELS TABLE "CURRENT REGISTRY" — PIN IT.
//
// The table is hand-written while the source of truth is
// src/zero-tvm/model-registry.ts (SHIPPED_MODELS / modelBranding). Nothing
// compared the two, so an add-model run or a param change could silently
// leave the public benchmarks page listing the wrong set of ?model= values or
// a stale branding name. These pin the param set, the absent default, the
// empty/unknown fallback and each row's branding name to the registry.
import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { SHIPPED_MODELS, specForParam, modelBranding } from '../../src/zero-tvm/model-registry.ts'

const ROOT = join(import.meta.dirname, '../..')
const html = readFileSync(join(ROOT, 'benchmarks.html'), 'utf8')
const start = html.indexOf('<section id="shipped">')
const end = html.indexOf('</section>', start)
const section = html.slice(start, end)
const tbody = section.slice(section.indexOf('<tbody>'), section.indexOf('</tbody>'))
const rows = tbody.split('<tr>').slice(1).map((r) => {
  const cells = r.split('<td>').slice(1).map((c) => c.split('</td>')[0].replace(/<[^>]+>/g, '').trim())
  return { paramCell: cells[0], specCell: cells[1] }
})

describe('benchmarks.html shipped-model table matches the registry', () => {
  it('lists exactly the SHIPPED_MODELS params plus the absent-default row', () => {
    const absent = rows.filter((r) => r.paramCell === '(absent)')
    expect(absent).toHaveLength(1)
    const listed = rows
      .filter((r) => r !== absent[0])
      .map((r) => (r.paramCell === '(empty/unknown fallback)' ? '' : r.paramCell))
    expect(listed.sort()).toEqual(SHIPPED_MODELS.map((m) => m.param).sort())
    expect(rows).toHaveLength(SHIPPED_MODELS.length + 1)
  })

  it('names the absent default and the empty/unknown fallback from the registry', () => {
    const absent = rows.find((r) => r.paramCell === '(absent)')!
    expect(absent.specCell).toContain(modelBranding(specForParam(null)).name)
    const fallback = rows.find((r) => r.paramCell === '(empty/unknown fallback)')!
    expect(fallback.specCell).toContain(modelBranding(specForParam('')).name)
  })

  it('every row starts with the registry branding name for its param', () => {
    for (const row of rows) {
      if (row.paramCell === '(absent)') {
        const name = modelBranding(specForParam(null)).name
        expect(row.specCell.startsWith(name), `default row "${row.specCell}" must start with "${name}"`).toBe(true)
        continue
      }
      const param = row.paramCell === '(empty/unknown fallback)' ? '' : row.paramCell
      const name = modelBranding(specForParam(param)).name
      expect(row.specCell.startsWith(name), `row ${param || '(fallback)'} says "${row.specCell}", expected prefix "${name}"`).toBe(true)
    }
  })
})
