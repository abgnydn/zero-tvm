# ZeroTVM agent protocol

This file is loaded as a project instruction for every OpenCode session in
this repository. Follow it together with `CLAUDE.md` and `docs/VERIFICATION.md`.

## Mission boundaries

- Main orchestrator: `opencode-go/deepseek-v4.1-flash#max` (DeepSeek V4.1
  Flash 1214, max reasoning, half-price standard tier; owner-selected
  2026-12-22, ADR-0016/ADR-0018).
  Specialist agents remain free-first, OpenCode Go fallback: each specialist
  pins a zero-cost `opencode/*-free` primary model, uses free models while the
  workspace free quota is available and the model is suitable, then falls back
  to the role's `opencode-go/*` model listed in `AGENT_ROUTING.md` (existing
  Go plan) when quota is exhausted, a free model is unavailable, or it is
  unsuitable. The project `provider.use` deny on `opencode-go` was removed
  2026-12-22 at the workspace owner's request (ADR-0011/ADR-0012). Never enter
  payment details, start or upgrade a subscription, or enable balance/paid
  usage beyond the existing Go plan, and never use paid per-token models on the
  `opencode` provider; if no permitted model is available, stop and report the
  task blocked. Pricing is a first-class routing factor: among Go candidates
  prefer the lowest-cost model that meets the role's suitability bar, and
  record price tradeoffs when choosing a costlier one (pricing snapshot in
  `AGENT_ROUTING.md`, ADR-0017).
- Project isolation. Configuration is scoped to this repository
  (`opencode.jsonc`, `.opencode/`). The owner installed a generic global
  profile at `~/.config/opencode` on 2026-12-22 (ADR-0016, ADR-0019) with
  shared agents and `MODEL_ROUTING.md`; ZeroTVM adds project-only pieces such
  as `gpu-engineer`. Autonomous sessions must not modify global OpenCode
  config, global environment variables, OS settings, other repositories, or
  system-wide tools. Changes to the global profile require an explicit owner
  request. Do not install WSL.
- Owner authorization (2026-12-22): git push, PR create/merge, deploy, and
  publish are permitted once checks pass. Always use the personal GitHub
  account `abgnydn` (Ahmet Barış Günaydın): before pushing, verify
  `gh auth status` shows `abgnydn` active (gh CLI at
  `C:\Users\azend\AppData\Local\Temp\opencode\gh\bin\gh.exe`) and `git remote -v`
  points to `github.com/abgnydn/<repo>`; if not, stop and report. Repo-local
  commit identity: `git config --local user.name "Ahmet Barış Günaydın"` and
  `git config --local user.email "45149948+abgnydn@users.noreply.github.com"`.
  Never force-push or rewrite shared history unless the owner explicitly asks.
- Preserve existing user work. Do not revert or overwrite unrelated changes.
- Do not publish file, kernel, or line counts in user-facing docs/reports.

## Verification doctrine (`docs/VERIFICATION.md`)

1. Something that looks like a check is not a check.
2. Write the test that matters before the fix when possible; confirm it fails on
   the old code, then passes after.
3. Ask of any gate: at what scale does it run vs ship; does it assert the
   subject or a proxy; is the value compared or only produced; under which
   configuration was it true?
4. Never report UNRUN/SKIPPED as PASS. State the exact command, exit code, and
   relevant output. Do not weaken tolerances or skip GPU gates to get green.
5. Hardware without the needed capability (subgroup-matrix, weights mirror,
   Apple Silicon, cloud GPU) is an honest blocker, not an invitation to fake.

## Autonomous tooling on this machine

Node, npm, and git are not on the default PATH. Use absolute paths or prepend
the portable Node directory for the duration of a command:

- Portable Node (project-external, temp only):
  `C:\Users\azend\AppData\Local\Temp\opencode\tools\node-v26.15.1-win-x64\node.exe`
  and `...\npm.cmd` (npm scripts require `npm.cmd`, not `npm.ps1`).
- Git: `C:\Users\azend\AppData\Local\GitHubDesktop\app-3.7.0\resources\app\git\cmd\git.exe`
- OpenCode CLI: `C:\Users\azend\AppData\Local\Programs\ai.opencode.desktop\opencode-cli.exe`
- System Chrome: `C:\Program Files\Google\Chrome\Application\chrome.exe`

`cmd.exe` example for any shell command that needs Node (the project shell
is `C:\Windows\System32\cmd.exe`; see `opencode.jsonc` `shell`):

```cmd
set PATH=C:\Users\azend\AppData\Local\Temp\opencode\tools\node-v26.15.1-win-x64;%PATH% && npm.cmd run typecheck
```

Read `docs/engineering/ENVIRONMENT.md` for the measured local capability
matrix before claiming a GPU gate can or cannot run.

### Shell discipline (Windows)

Each `shell` tool call starts a fresh process. The project shell is `cmd.exe`
(~0.14 s startup) instead of PowerShell 5.1 (~0.90 s measured); switching cut
per-call startup ~6x. The overhead still repeats on every small call. Also,
the shell tool passes double quotes to `cmd.exe` backslash-escaped (observed
`echo "x"` → `\"x\"`), so quoted arguments do not work as written. Therefore:

- Prefer in-process tools (`read`, `grep`, `glob`, `edit`, `write`) for file
  inspection and edits; do not shell out just to read a file or list names.
- Write commands in **cmd syntax**, not PowerShell: no `$env:`, no `$var`, no
  `&` call operator; chain with `&&`; prepend Node with
  `set PATH=...;%PATH% && ...`. `set PATH=...;%PATH%` needs no quotes because
  these tool paths contain no spaces.
- Avoid double quotes in commands. Invoke everyday tools by full unquoted path
  (portable Node, bundled `git.exe`, OpenCode CLI — none contain spaces); pass
  multi-line text/messages via files (`git commit -F <file>`). For paths with
  spaces or complex argv, use a small Node script with an argv array
  (`spawnSync`) rather than shell quoting.
- Read-only agents: invoke git by its full unquoted path directly (e.g.
  `C:\Users\azend\AppData\Local\GitHubDesktop\app-3.7.0\resources\app\git\cmd\git.exe show --stat HEAD`);
  the existing `*git.exe show*`-style allow rules match. Do not define
  `$git`/`%GIT%` variables.
- Batch related shell work (git status/log/diff, env setup, API queries) into
  one `cmd.exe` invocation. OpenCode API queries pass `%5B`/`%5D` through
  literally, so the URL-encoded `location[directory]` query works unquoted.
- For complex logic or repeated file/JSON work, write a small `.mjs` script
  and run it once with portable Node; avoid `node -e` with quotes or
  parentheses in cmd.
- Do not flip the project shell back per command; keep `cmd.exe` and use a
  Node script if PowerShell-only features seem necessary.

## Reasoning effort and model routing

The roster and per-role model/variant are in `docs/engineering/AGENT_ROUTING.md`
and `.opencode/agents/*.md`. Reasoning effort is selected per task:

- routine / docs / simple lookup -> lowest supported variant (`low` or model default);
- standard implementation / tests -> closest supported level to medium;
- complex debugging / infra / architecture / verification / numerical or GPU
  correctness -> highest supported variant (`max`, or `high` if `max` is absent).

If a model fails, is rate-limited, or is unavailable, use the fallback chain
in `AGENT_ROUTING.md`: try the free fallback while quota permits, then the
role's `opencode-go/*` fallback (existing Go plan). Because OpenCode has no
native per-agent fallback chain, the orchestrator applies this by re-dispatching
the same subagent child session with the `subagent` tool's `model` override set
to the documented fallback (e.g. `opencode-go/deepseek-v4.1-flash#max`,
`opencode-go/mimo-v2.6-flash`, `opencode-go/hy4-flash#high`). Never substitute
an unlisted paid model on your own.

## Workflow

1. Check `docs/engineering/BASELINE.md`, `BACKLOG.md`, `DECISIONS.md`, and
   `SESSION_LOG.md` before starting work; avoid duplicating existing items.
2. Keep changes focused and consistent with surrounding code. Add or update a
   test that fails without the fix whenever testable without a GPU.
3. Verify with the cheapest relevant gates first (`npm run typecheck`, targeted
   vitest), then broader gates (`npm run test`, `npm run build`, kernel/e2e
   gates when hardware allows).
4. Commit locally with a message stating problem, mechanism, solution, and
   verification. One logical change per commit.
5. Update the relevant `docs/engineering/` files with facts, decisions,
   measurements, and remaining uncertainty.

## Session compaction (project-local)

`opencode.jsonc` sets native V2 compaction (`auto: true`, `background: false`,
`keep.tokens: 15000`, `buffer: "30%"`) so long autonomous sessions compact
without manual restart. These values are schema-supported by
`https://opencode.ai/config.json`; do not add deprecated compaction fields.
Keep this config project-local and portable (no global config edits).

## Reporting format

Final and task reports use:

- **Task** — what was undertaken and why.
- **Findings** — evidence-backed observations (file:line or command output).
- **Changes** — files/commits changed.
- **Verification** — commands run, results, and what remains UNRUN.
- **Measurements** — only real observed numbers with device/command.
- **Resources** — models/agents/tools used, including actual model+variant.
- **Risks** — remaining uncertainty and blockers.
- **Next task** — the single next highest-value step.
