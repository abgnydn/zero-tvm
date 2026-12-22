# model-routing-optimizer (portable kit)

A project-local, copy-in template for a **daily model-fit review** of OpenCode
agents. Extracted from ZeroTVM's setup (see `docs/engineering/MODEL_ROUTING_OPTIMIZER.md`
and `DECISIONS.md` ADR-0013) so other projects can adopt the same guarded loop
without touching global OpenCode configuration.

## Why a template instead of one global automation

OpenCode automations are project-scoped: this repo's automation targets this
repo's session and cannot manage another project. A truly cross-project
scheduler would require global config/plugin/OS settings, which violates the
project-isolation rule. The portable kit stays copy-in per project; each
project opts in with its own project-scoped automation.

## Files

| File | Purpose |
| --- | --- |
| `PLAYBOOK.md` | Generic daily review procedure, guardrails, and decision thresholds |
| `ROUTING.md` | Starter routing/roster/fallback/validation doc for the target project |
| `LOG.md` | Starter dated decision log |
| `WINDOWS_SHELL.md` | Optional Windows cmd.exe shell switch guidance and caveats (project-scoped) |
| `cmd.shell.example.jsonc` | Optional `"shell"` snippet to merge into the target project's `opencode.jsonc` |
| `config.example.json` | Project-local configuration (paths, providers, schedule, sources) |
| `scaffold.mjs` | Copies the kit into a target project's `docs/model-routing/` with placeholders filled |

## Adopt in another project

Requires Node (any modern version). From this repo, with the target project
path as `--target`:

```sh
node tools/model-routing-optimizer/scaffold.mjs \
  --target /path/to/other-project \
  --project "Other Project" \
  --cron "0 9 * * *" \
  --tz "Asia/Bangkok"
```

The script writes only inside the target's `docs/model-routing/` directory; it
never touches `.git`, OpenCode global config, or automation state. It refuses
to overwrite existing files unless `--force` is given. After scaffolding:

1. Run `node tools/model-routing-optimizer/scaffold.mjs --print-prompt --target /path/to/other-project`
   and use the printed prompt to create a **project-scoped** OpenCode
   automation in that project (or ask that project's agent to create it from
   `docs/model-routing/OPTIMIZER.md`).
2. Fill in the target project's roster and fallback matrix (or let the daily
   review discover agents from `.opencode/agents/*.md` and update it).
3. Keep the automation prompt free-first: free models first, fallback provider
   only when free quota is exhausted, unavailable, or unsuitable.
4. Optional on Windows: if the target's commands are cmd-compatible, merge
   `docs/model-routing/cmd.shell.example.jsonc` into that project's
   `opencode.jsonc` after reading `docs/model-routing/WINDOWS_SHELL.md` (it cuts
   shell startup ~6x; keep it project-scoped and never edit global config).

## Baseline run in the target project

A new project can start with no model changes; the first daily run verifies
the catalog and logs a row. Do not copy another project's model pins blindly:
the catalog is location-scoped and each project's roles/tasks differ.
