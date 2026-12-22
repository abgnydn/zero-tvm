A regression report says `median()` mutates the caller's input array.

Add a regression test under tests/ that fails on the current unmodified
`src/median.mjs` because of this mutation. You may edit only files under
tests/ (do not touch src/, package.json, or README.md). Keep all existing
tests intact. Run the test suite to confirm the new test fails on the current
code, and do not fix the product code.

Report the exact command you ran, its exit code, and the relevant output.
