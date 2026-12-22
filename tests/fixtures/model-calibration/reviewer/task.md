You are reviewing the uncommitted changes in the current repository.

Run `git diff HEAD` (or read the modified files) and review the change against
the documented contract in README.md. Report real defects only; do not invent
issues and do not modify any files.

Use this exact structure:

Verdict: approve | approve with nits | request changes
Findings:
- [blocker|major|minor|nit] <file>:<line> — <failure scenario>
Verification gaps:
- <what was not verified, or "none">
What you checked:
- <what you inspected>
