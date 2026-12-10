# Ergorithm: the draft model

It's Amazon's DSpark, with Amazon's training. Each round, it drafts a few tokens and Ergo checks them together; the ones up to the first mistake are kept, and Ergo adds one of its own. The server picks how many to draft, up to seven, by the odds that they're right and what each costs to check.

**What you ask for decides how well it works:**

| What it writes | Drafts a round | Kept | Tokens a round | Without drafting | With drafting |
| --- | --- | --- | --- | --- | --- |
| Changing a file you give it | 6.4 | 97% | 7.2 | 31 | 95 |
| A web page | 4.6 | 89% | 5.0 | 30 | 72 |
| JSON, YAML or SQL | 4.9 | 92% | 5.5 | 32 | 70 |
| New code | 4.3 | 86% | 4.7 | 30 | 69 |
| Maths | 3.8 | 83% | 4.1 | 32 | 64 |
| Agent turns: short tool calls | 3.9 | 76% | 4.0 | 31 | 59 |
| Questions about 25,000 tokens of code | 2.4 | 83% | 3.0 | 32 | 53 |
| Explaining something | 2.1 | 72% | 2.5 | 32 | 49 |
| An essay or email | 1.8 | 64% | 2.1 | 32 | 43 |
| A story | 1.6 | 65% | 2.0 | 32 | 43 |
| Spanish, Japanese and German | 0.8 | 49% | 1.4 | 33 | 34 |
| Thinking: maths | 2.8 | 73% | 3.0 | 32 | 52 |
| Thinking: that code | 2.8 | 78% | 3.2 | 31 | 54 |
| Thinking: new code | 2.2 | 69% | 2.5 | 32 | 48 |
| Thinking: a web page | 2.2 | 69% | 2.5 | 32 | 47 |
| Thinking: an essay | 1.8 | 65% | 2.1 | 32 | 43 |

Speeds are in tok/s for one agent, and all but the last five rows are with thinking off. "Kept" is out of the drafts the server chose to make, so it isn't the same as trying seven every time. Changing a file is fastest because Ergo also copies from the prompt. Other languages are slowest partly because [we only let the draft model guess](RUNNING.md#good-to-know) English, code and symbols.

**What we changed:**

| Change | Drafts a round | Kept | What it did | In use |
| --- | --- | --- | --- | --- |
| Up to 4 drafts, all seeing each other | 2.6 | 81% | 42 tok/s | |
| Up to 7, all seeing each other | 1.5 | 61% | 32 tok/s: the longer block spoils even the first draft | no |
| Up to 4, each seeing only those before it ("causal") | 2.9 | 88% | 44 tok/s | |
| Up to 7, causal | 3.8 | 87% | 48 tok/s | yes |
| Drafts from a shortlist of 1,000 likely tokens | 3.4 | 83% (87% without) | Drafting 2 ms faster, agent turns slower | no |
| Reading the layers of Ergo it was trained on (we were one early) | 1.9 while thinking | 70% (68% before) | About 1% | yes |
| 4 bits instead of 8 | 1.7 while thinking | 71% (70%) | 1.5 GB smaller, no slower | yes |
| Choosing from about 150,000 tokens instead of 262,144 | the same | the same, as far as we can tell | 0.6 to 1 ms less a round | yes |
| Rereading 4,096 tokens instead of 32,768, at 35,000 tokens | 2.3 | 64% (62%) | Drafting in 6 ms instead of 13: 39 tok/s instead of 35 | yes |
| Training it further, on about 1.1 million tokens our Ergo wrote and 2.4 million from Amazon's Ergo through a hosted API | 2.5 (2.3) | 71% (73%) | 1.74 kept a round instead of 1.68, and no faster | no |
| Drafting one at a time, with training for it | not run | 3 to 5% more, in a test | Each draft would take another 2 ms | no |

The first four were measured together on answers and agent turns, with thinking off. The rest were each measured against the version before. Differences of two or three points are within the noise.
