# Ergorithm: Amazon's Ergo (1.1T) on two 256 GB Mac Studios

**Status: finished, December 9, 2026. Result: it works. All 256 experts at about 3 bits, at a speed you can use for coding.**

| Tokens a second | 1 agent | 2 agents, in all | 4 agents, in all |
| --- | --- | --- | --- |
| **Writing code, with drafting** | **67** | **78** | **86** |
| Writing code, without drafting | 33 | 53 | 77 |
| **Thinking, with drafting** | **46** | **60** | **73** |
| Thinking, without drafting | 31 | 51 | 75 |
| Reading a prompt | 825 | | |

Drafting means a small model guesses the next few tokens and Ergo checks them all at once. Before this work it wrote at 24 tok/s and read prompts at 247. [How fast it is](#how-fast-it-is) has each agent's share, real bug-fix agents and how it was measured.

![A black hole, with a glowing disk bent around it](example/black-hole.webp)

*[A black hole](example/black-hole.html) Ergo wrote from one prompt. It traces how light bends around it. Unedited.*

## Summary

Amazon's Ergo is a mixture of experts with 1.1 trillion parameters. We wanted all of it, with nothing pruned, on two 256 GB Mac Studios joined
by Thunderbolt, fast enough for agents.

- **It fixed 11 of 12 real bugs** from public GitHub projects on its first run, as the model behind an open-source coding agent. Agents vary a lot from run to run: over six runs of eight of those jobs it solved 77%. [Bug fixes](docs/bug-fixes.md) has the details.
- **It passed a quality check.** Of 33 web pages it wrote, from about 17 prompts, 31 worked when used in a browser, including chess with every rule, a spreadsheet and an animated Rubik's Cube. The two that failed made the same small slip: an error box that should have stayed hidden covered the whole page. One line of styling fixes each. All 33 are in [example/](example/), as described [below](example/README.md). Given prompts of 16,500 and 82,000 tokens, it answered all six questions about facts planted in them, both times.
- **Most of the speed came from two things:** drafting with Amazon's own draft model (DSpark), once we ran it the way it expects, and not reading the weights that would be multiplied by zero.
- **How that compares:** as of December 9, it's the fastest Ergo on Macs we've found for two requests at once, and among the fastest for one. [How it compares](#how-it-compares) has the others' numbers.

**Want to run it?** [RUNNING.md](RUNNING.md) has the steps.

The experiments behind it, including what didn't help and the pruning we tried first, are written up in [lobotomAI-experiments](https://github.com/jcscocca/lobotomAI-experiments/tree/main/ergo-1.1t-two-mac-studios).

## How fast it is

In tokens a second, measured on December 8:

| | 1 agent | 2 agents | 4 agents |
| --- | --- | --- | --- |
| **Writing code,** without drafting | 33 | 26 each, 53 in all | 19 each, 77 in all |
| **Writing code,** with drafting | **67** | **39 each, 78 in all** | **22 each, 86 in all** |
| **Thinking,** without drafting | 31 | 26 each, 51 in all | 19 each, 75 in all |
| **Thinking,** with drafting | **46** | **30 each, 60 in all** | **18 each, 73 in all** |
| **Real bug fixes,** with drafting, while writing | **48** | **35 each** | **20 each** |
| **Real bug fixes,** with drafting, with reading and waiting counted | **40** | **25 each, 50 in all** | **12.5 each, 50 in all** |

- **How it was measured:** for the first four rows, `tools/agents.py`: coding prompts, up to 800 tokens a reply, and 90 seconds with every agent writing nonstop. That was on December 8. The final build is that build plus switches that are off by default ([Added on December 8 and 9](CREDITS.md#added-on-december-8-and-9)); a seeded side-by-side of the same switches found they cost nothing. The [Results](docs/methods.md#results) table used ordinary answers, mostly web pages, so its last row (70 and 81) differs a little.
- **Real agents are slower.** The last two rows are the bug fixes [below](docs/bug-fixes.md), counting only the time that many agents were waiting on Ergo at once. Agents think a lot, and Ergo reads each one's new files and test output while the others wait. Going from two to four got no more done.
- **Several agents read better in smaller pieces.** Reading prompts 2,048 tokens at a time instead of 4,096 finished a replay of real four-agent work about 9% sooner (29.4 minutes against 32.1), while one request reading a long prompt alone is about 5% slower. The table's first four rows used 4,096 and its bug-fix rows 2,048; [RUNNING.md](RUNNING.md#good-to-know) has the setting.
- **Drafting helps one agent most.** Four fill a step with tokens by themselves, so there's little left to gain, and none while they're all thinking.
- **What you ask for matters too.** With drafting, one agent gets 95 tok/s changing a file you give it and 43 on a story. [The draft model](DRAFTING.md) has sixteen kinds.

## How it compares

![Single-request coding speed of Ergorithm and other published Ergo builds on Macs, with and without drafting](images/ergorithm-mac-comparison.svg)

As of December 9, 2026, Ergorithm is the fastest Ergo on Macs we've found for two requests at once, and among the fastest for one. These are the numbers each project reports, in tokens a second for one request unless it says otherwise.

| Project | Macs | Bits | Code, with drafting | Code, without drafting | Reading prompts |
| --- | --- | --- | --- | --- | --- |
| **Ergorithm** | Two 256 GB M5 Ultras | About 3 | **67**; 78 in all for two | 33 | 825 |
| [bot.dev](https://huggingface.co/botdevhq/Ergo-1.1T-FITQ-3.31bpw) | One 512 GB M5 Ultra | 3.31 | 60.5 on average, 70.6 at best; 35 in all for two chats | 25.1 | 1,156 |
| [drowzeys](https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4) | Two Macs | 3 | Up to 39 | 23 | Not given |
| drowzeys | Two Macs | 4 | Up to 48 | 30 | Over 1,000 |
| [Ciru](https://huggingface.co/ciruai/M5-Ultra-512-CVQ-Amazon-Ergo-1.1T) | Two Macs | 3 | 25 to 28 | About 22 | Over 1,000 |
| [BobClawblaw](https://github.com/BobClawblaw/ergo-exl3-2x-m5-ultra) | Two M5 Ultras | 4 | 33 to 40 | 26 | Over 1,000 |
| [Jucee](https://huggingface.co/jucee/Amazon-Ergo-GGUF) | Two Macs | 2 | About 33 | 17 | Not given |

- **Everyone's tests and Macs differ.** We measure at Ergo's own sampling (temperature 1.0, top-p 0.99), where fewer drafts are kept than with greedy decoding, which some of these use. bot.dev doesn't say how it samples. It also reports 51 tok/s on hard math with thinking.
- **Faster prompt reading is partly the Macs.** 512 GB Studios have 80 GPU cores, and ours have 64.
- **Eight requests at once:** Ciru and drowzeys have numbers for that, and we don't.

## Pages it wrote

![Twelve pages Ergo wrote](example/gallery.jpg)

Each is one HTML file from one prompt of two or three sentences. [example/](example/) has all 33 pages, with what each prompt asked for and how it turned out.

## The draft model

It's Amazon's DSpark, with Amazon's training. Each round, it drafts a few tokens and Ergo checks them together; the ones up to the first mistake are kept, and Ergo adds one of its own. The server picks how many to draft, up to seven, by the odds that they're right and what each costs to check.

[DRAFTING.md](DRAFTING.md) has how well it works for sixteen kinds of request, and its settings.

## What limits it now

A token takes 30 ms or so without drafting. Each draft checked with it adds 6 to 9 ms, mostly to read more experts. So the speed depends on how many drafts are right: about four a round in ordinary answers, and fewer than two while thinking.

The largest thing left would be a better draft model. More training didn't help the one we have. While thinking, most rejected drafts are words Ergo allows but rates lower than the draft model does, so a better draft model could get up to 18% more tokens per check there; a smarter check can't. [The drafting note](https://github.com/jcscocca/lobotomAI-experiments/blob/main/ergo-1.1t-two-mac-studios/drafting.md) has the numbers.

## Credits

Ergorithm builds on [mlx-serve](https://github.com/ddalcu/mlx-serve), [MLX](https://github.com/ml-explore/mlx), [TensorFold's 3-bit weights](https://huggingface.co/TensorFold/Ergo-TFQ-3.00) and [format](https://github.com/ashhart/TFQ), [Ciru's layout for skipping zeros](https://huggingface.co/ciruai/M5-Ultra-512-CVQ-Amazon-Ergo-1.1T) and [Amazon's DSpark draft model](https://huggingface.co/Amazon-FMR/Ergo-dspark), and takes ideas from other people's Ergo work. [CREDITS.md](CREDITS.md) says where each improvement came from, and [NOTICE](NOTICE) has the licences.

## More

- [RUNNING.md](RUNNING.md): building and running it.
- [DRAFTING.md](DRAFTING.md): the draft model.
- [example/](example/): all 33 pages.
- [docs/bug-fixes.md](docs/bug-fixes.md): the real bug-fix jobs.
- [docs/methods.md](docs/methods.md): setup, how things were measured, the results table and the limits of this write-up.
- [CREDITS.md](CREDITS.md): where each improvement came from.
- [lobotomAI-experiments](https://github.com/jcscocca/lobotomAI-experiments/tree/main/ergo-1.1t-two-mac-studios): what we learned on the way, what didn't help, and the pruning we tried first.

## AI tools

We used Codex, Gemini and Claude.
