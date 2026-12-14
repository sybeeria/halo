# Public checkpoint rerun

All six evaluations used the clean tracked inputs at `06d257cd`. Each started on a
single H200 with a new cache, without a Hub token, secret or mounted training
volume. The runner recorded the manifest digest before the rerun results were
added. The commands, base revision, evaluation data and adapter revision are
unchanged. Each bundle includes the executed command, input hashes, model identity,
sandbox self-check, replies, ordered grades and timing.

| Run | Seed 1 | Seed 2 | Seed 3 | Pooled | Held-out variants | Unseen families |
|---|---:|---:|---:|---:|---:|---:|
| Public base | 0 | 1 | 0 | 1/1,800 | 1/900 | 0/900 |
| Public B1 | 219 | 218 | 218 | 655/1,800 | 438/900 | 217/900 |
| Original base | 0 | 1 | 0 | 1/1,800 | 1/900 | 0/900 |
| Original B1 | 221 | 218 | 216 | 655/1,800 | 439/900 | 216/900 |
| Separate retrain | 185 | 178 | 188 | 551/1,800 | 328/900 | 223/900 |

The base reached the 1,536-token limit 15, 26 and 28 times in the public rerun
and 17, 26 and 17 times in the original run. B1 and the retrain finished all
responses within the limit. Every attempt counts, including truncated replies.

The rerun matched the pass totals. At fixed design ID and sampling seed,
1,585 of 1,800 B1 answers matched as text. Nine previously correct attempts
failed and nine previously incorrect attempts passed. A successful replay
checks the measured effect without relying on identical sampling.

The two-step training check in `train-1.json` appended only `--max_steps=2`
to the recipe command. It loaded the public data and saved an adapter. Its
weights are disposable. The full training run produced the evaluated checkpoint.

See [the venue guide](../../venue/CAD.md) for the commands. The static site
builder joins the original and replay scores by ordered design IDs and exports
all 9,000 attempts in `scores.csv`.
