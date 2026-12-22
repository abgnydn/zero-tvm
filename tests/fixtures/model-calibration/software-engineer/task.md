Fix the failing test in this repository without weakening the specification.

Read README.md, src/slugify.mjs, and tests/slugify.test.mjs. The regression
test for leading/trailing punctuation currently fails. Fix the implementation
so all rules in README.md hold for edge cases too (for example input
consisting only of punctuation, mixed separators, or empty input), add at
least one edge-case test, and run the test suite with Node.

Do not weaken or delete existing tests, do not add dependencies, and do not
commit. Report the exact commands you ran, their exit codes, and the final
test output.
