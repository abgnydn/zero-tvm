#!/usr/bin/env node
// Portable scaffold for the daily model-routing review kit.
//
// Copies PLAYBOOK.md / ROUTING.md / LOG.md / config.example.json into
// <target>/docs/model-routing/ with project/cron/tz placeholders filled.
// Writes ONLY inside the target's docs/model-routing directory; never touches
// global OpenCode config, automation state, or git. Refuses to overwrite
// existing files unless --force is passed.
//
//   node scaffold.mjs --target <project-dir> [--project "Name"]
//     [--cron "0 9 * * *"] [--tz "Asia/Bangkok"] [--force] [--dry-run]
//   node scaffold.mjs --target <project-dir> --print-prompt
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = dirname(fileURLToPath(import.meta.url))
const OUT_REL = join('docs', 'model-routing')

function usage(code = 0) {
  const text = `Usage: node scaffold.mjs --target <project-dir> [options]
  --project <name>    Project display name (default: target directory name)
  --cron <expr>       Daily review cron expression (default: 0 9 * * *)
  --tz <iana>         Timezone for the scheduled prompt (default: local zone)
  --force             Overwrite existing files in <target>/docs/model-routing
  --dry-run           Print planned writes without creating files
  --print-prompt      Print the project-scoped automation prompt and exit
  --help              Show this help`
  console.log(text)
  process.exit(code)
}

function parseArgs(argv) {
  const out = { force: false, dryRun: false, printPrompt: false }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--help' || a === '-h') usage(0)
    else if (a === '--force') out.force = true
    else if (a === '--dry-run') out.dryRun = true
    else if (a === '--print-prompt') out.printPrompt = true
    else if (a === '--target' || a === '--project' || a === '--cron' || a === '--tz') {
      const v = argv[++i]
      if (!v) { console.error(`missing value for ${a}`); usage(2) }
      out[a.slice(2)] = v
    } else { console.error(`unknown option: ${a}`); usage(2) }
  }
  if (!out.target) { console.error('--target is required'); usage(2) }
  return out
}

function buildPrompt(project) {
  return [
    `Daily model-fit review for ${project}.`,
    'Read and follow docs/model-routing/OPTIMIZER.md and docs/model-routing/config.json in this project.',
    'Verify the authoritative OpenCode catalog for this project\'s directory via /api/provider and /api/model, using the OpenCode CLI available on this machine.',
    'Read the agent files in .opencode/agents/, docs/model-routing/ROUTING.md, docs/model-routing/LOG.md, and any project validation/experiment logs named there.',
    'Check the primary online sources listed in config; treat public leaderboards as weak context only and record unreachable sources honestly.',
    'Apply only evidence-backed updates per the playbook decision rules; keep agent primaries free-first with the configured fallback provider.',
    'Never enter payment details, start or upgrade a subscription, enable paid balance/usage, or edit global OpenCode config or other projects. Push/PR/deploy/publish only when the project owner authorizes it and only under the project configured personal account and remote (verify account first; never force-push); otherwise commit locally only.',
    'Run at most maxDailyProbes tiny read-only probes only if free quota is available and a concrete candidate/doubt exists; skip probes if quota is exhausted.',
    'Append a dated row to the routing log with catalog delta, evidence, probes/verification, decision, actual models used, and anything unreachable/UNRUN. Commit changes locally (or log no-change) and finish with a concise report.',
  ].join(' ')
}

const args = parseArgs(process.argv.slice(2))
const target = resolve(args.target)
if (!existsSync(target) || !statSync(target).isDirectory()) {
  console.error(`target is not an existing directory: ${target}`)
  process.exit(2)
}
const project = args.project || basename(target)
const cron = args.cron || '0 9 * * *'
const tz = args.tz || Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'

if (args.printPrompt) {
  console.log(buildPrompt(project))
  console.log('')
  console.log(`Suggested project-local automation trigger: cron "${cron}" (${tz})`)
  process.exit(0)
}

const outDir = join(target, OUT_REL)
const files = [
  { from: 'PLAYBOOK.md', to: 'OPTIMIZER.md', text: true },
  { from: 'ROUTING.md', to: 'ROUTING.md', text: true },
  { from: 'LOG.md', to: 'LOG.md', text: false },
  { from: 'WINDOWS_SHELL.md', to: 'WINDOWS_SHELL.md', text: true },
  { from: 'cmd.shell.example.jsonc', to: 'cmd.shell.example.jsonc', text: false },
  { from: 'config.example.json', to: 'config.json', json: true },
]

if (!args.force) {
  const clashes = files.map((f) => join(outDir, f.to)).filter((p) => existsSync(p))
  if (clashes.length) {
    console.error('refusing to overwrite existing files (use --force):')
    for (const p of clashes) console.error(`  ${p}`)
    process.exit(1)
  }
}

const planned = []
for (const f of files) {
  const src = readFileSync(join(HERE, f.from), 'utf8')
  let dst
  if (f.json) {
    const cfg = JSON.parse(src)
    cfg.project = project
    cfg.schedule = { cron, tz }
    dst = JSON.stringify(cfg, null, 2) + '\n'
  } else {
    dst = f.text ? src.replaceAll('__PROJECT_NAME__', project) : src
  }
  planned.push({ path: join(outDir, f.to), content: dst })
}

if (args.dryRun) {
  console.log(`dry run: would write into ${outDir}`)
  for (const p of planned) console.log(`  ${p.path}`)
  process.exit(0)
}

mkdirSync(outDir, { recursive: true })
for (const p of planned) writeFileSync(p.path, p.content, 'utf8')
console.log(`scaffolded ${project} into ${outDir}:`)
for (const p of planned) console.log(`  ${p.path}`)
console.log('')
console.log('Next: create a project-scoped OpenCode automation in the target project with this prompt:')
console.log('---')
console.log(buildPrompt(project))
console.log('---')
console.log(`Suggested trigger: cron "${cron}" (${tz})`)
