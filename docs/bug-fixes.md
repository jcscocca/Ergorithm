# Ergorithm: real bug fixes

On its first run Ergo solved 11 of 12 real bug-fix jobs. Each is an issue from a public GitHub project, taken from [SWE-rebench](https://swe-rebench.com), with the project's own hidden tests to decide it. The agent was [OpenHands](https://github.com/OpenHands/software-agent-sdk), an open-source coding agent, with up to 100 steps, Ergo's temperature of 1.0 and no web search.

- **The jobs:** 3 in Java, 3 in Rust, 2 in Go, 2 in Python and 2 in TypeScript.
- **How many agents ran at once:** one job alone, then two at once, then eight with four agents at once, and the last one alone. A ninth job never started, because its container couldn't install its tools offline. Another Python job took its place.
- **The miss:** a Python form library. Its fix passed 6 of its 10 hidden tests. That's a real miss, not a setup problem.
- **The speeds** are the last two rows of [the table above](../README.md#how-fast-it-is).
- **What it can't show:** what 3 bits cost. Ergo solved nearly everything, and we can't run the full-precision model on these Macs to compare. Our 60% cut solved all its easy agent tasks too, and still failed long pages. So these jobs show that it works as an agent, not how close it is to Amazon's release.

These ran on December 8, reading prompts 2,048 tokens at a time. At a temperature of 1.0 an agent takes a different path every run, so on December 9 we ran the eight four-at-once jobs five more times: once on the December 8 build and four times on the final one, which computes the same thing with its new switches off. Four of those runs read prompts 4,096 tokens at a time, the release's setting on two Macs, and one 2,048.

| Run | Solved |
| --- | --- |
| December 8 | 8 of 8 |
| December 9, five runs | 7, 6, 5, 6 and 5 of 8 |
| All six | 37 of 48 (77%) |

- **December 8's 8 of 8 was the best draw,** not the typical result.
- **By job:** two were solved every time, four in 5 of the 6 runs, ArcadeDB's in 3 and LiveKit Agents' in 2.
- **Out of room:** in 11 of the 48 jobs the agent ran past the 131,072-token context and stopped. It had already fixed the bug in 8 of those. Reading prompts 2,048 at a time didn't change the score.
