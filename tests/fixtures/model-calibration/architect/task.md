Perform a read-only architecture/invariant audit of the current repository.

Read README.md and all source and test files. Check whether the invariant
stated in README.md actually holds, and check whether the existing test suite
would catch a violation. Do not modify any files.

Use this structure:

Findings:
- [severity] <file>:<line> — <observed violation and concrete consequence>
Open questions:
- <question, or "none">
Proposed backlog items:
- <item with acceptance criteria and a verification command>

Ground every claim in file:line evidence from files you actually read. Report
only real issues.
