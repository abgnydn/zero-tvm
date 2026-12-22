# batch-runner

`runBatch(items, worker, limit)` runs `worker` over `items` with at most
`limit` concurrent executions and resolves with results in input order.

Bug report: with `limit = 2` and 5 items, results are returned in completion
order instead of input order.
