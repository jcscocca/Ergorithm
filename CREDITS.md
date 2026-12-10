# Ergorithm: where each improvement came from

Some of this is other people's work, some is their idea built our way, and some we found through testing.

## What we built on

| Piece | From |
| --- | --- |
| Ergo and its DSpark draft model | Amazon: [Ergo](https://huggingface.co/Amazon-FMR/Ergo), [DSpark](https://huggingface.co/Amazon-FMR/Ergo-dspark) |
| The 3-bit weights and their format | [TensorFold](https://huggingface.co/TensorFold/Ergo-TFQ-3.00), [TFQ](https://github.com/ashhart/TFQ) |
| The experts' second halves, stored so that zeros can be skipped | [Ciru](https://huggingface.co/ciruai/M5-Ultra-512-CVQ-Amazon-Ergo-1.1T) |
| The server, including splitting models over two Macs and drafting | David Dalcu's [mlx-serve](https://github.com/ddalcu/mlx-serve) |
| Running Ergo on one Mac with mlx-serve | [STRML](https://github.com/STRML/mlx-serve) |
| The GPU framework and the fast link between the Macs | Apple's [MLX](https://github.com/ml-explore/mlx) |

## Taken from other projects

| Improvement | From | What we changed |
| --- | --- | --- |
| Reading prompts in blocks of 64 tokens on the GPU's tensor units | Code adapted from [TensorFold](https://github.com/ashhart/TensorFold). [drowzeys](https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4) had shown that it helps | Fitted it to our server |
| Sending the sums between the Macs in fewer bits | drowzeys (8 bits) and [BobClawblaw](https://github.com/BobClawblaw/ergo-exl3-2x-m5-ultra) (16) | We use 12, since 8 changed the answers, and use them for checking drafts too |
| Drafting for Ergo | drowzeys and TensorFold did it first. [llama.cpp](https://github.com/ggml-org/llama.cpp) showed us how the draft model works | Built it into mlx-serve for two Macs |
| Choosing how many drafts to check by how long each costs | TensorFold and drowzeys | Wrote our own version |
| Skipping the experts' zeros | Ciru's idea and weights | Wrote our own GPU code for two Macs, and worked out the order and scale of their neurons |
| Which of Ergo's layers the draft model reads | [vLLM](https://github.com/vllm-project/vllm) | We'd been one layer early: about 1% |
| Conversations kept on the SSD | [Jucee](https://huggingface.co/jucee/Amazon-Ergo-GGUF) | Used mlx-serve's own, and made it work on two Macs: 1 to 3 seconds to return to a conversation that took 48 to read |
| Copying repeated text straight from the prompt | mlx-serve, on one Mac | Made it work on two, with longer runs |
| Using both Thunderbolt cables | MLX | Turned it on for Ergo |
| A shorter list of tokens for the draft model to choose from | [HawkBearPig's drafter](https://huggingface.co/HawkBearPig/Ergo-dspark-EXL3-4bit-english-code) used a list of 152,064 ASCII tokens, and [Jucee](https://huggingface.co/jucee) cut down a draft model's head for another model | We picked our own list of 151,680: tokens made of English letters, code, common symbols and emoji, and the special tokens. 0.6 to 1 ms less a round |

## Discovered through testing

| Improvement | What it did |
| --- | --- |
| Whole experts on each Mac, instead of half of each one | Prompts went from 247 to 524 tok/s. drowzeys and BobClawblaw were already doing this, but we only found out later |
| A causal draft block | One request went from 42 to 48 tok/s. Amazon's model card doesn't mention it |
| Drafting for two requests in the same step | Two requests went from 38 to about 47 tok/s |
| Both requests' drafts in one pass, and checks of up to 16 tokens | Two requests went from 54 to 59 tok/s |
| Drafting while thinking | Thinking went from 26 to 34 tok/s. This fixed our own bug |
| A drafting policy that learns only one number | Won back 10% that our first policy lost |
| The shared expert split by each step's load | About 5% for two requests |
| A faster output head for several tokens at once | Checking four tokens got 2.4 ms faster |
| Faster small steps: the router, the norms, merging the attention heads, and choosing which experts and neurons to run | 3 to 6 ms a step, so one request went from 65 to about 70 tok/s |
| Drafting for three and four requests in the same step | With four, each went from 17 to 22 tok/s in answers |
| Starting each check's GPU work early, and drawing drafts without a sort | About 2% |
| A draft model that rereads 4,096 tokens instead of 32,768 | About 10% in long conversations |
| Faster attention for a few tokens over a long conversation | Checking three drafts at 80,000 tokens got 9 ms faster |
| Sending part of a prompt's sums while the GPU works | Prompts went from 765 to 796 tok/s |
| Counting only the new part of a returning conversation against memory | With four long agents, turns spent under half as long waiting for room. The whole job took about as long, since the others wrote faster meanwhile |
| GPU waits that give up | If one Mac's server quits or freezes, the other frees itself within seconds or about a minute, where it could stay stuck until a restart |
| Faster reading of the 3-bit weights while writing: small views of the weight banks, a shuffle and cheaper arithmetic in the decoder, and the 8-bit scales widened once instead of on every use | One request went from 23.3 to 24.9 tok/s, before drafting. A Gemini research report pointed at the scales |
| Working in float32 instead of half precision, with 8-bit weights for everything but the experts | Our answers had drifted from llama.cpp's. Half precision's rounding was the cause, and float32 brought them back to llama.cpp's own noise, for 4% of the speed |
| Fewer, larger GPU launches: attention's three inputs, the router and the sums each in one launch, and the first layers sent to the GPU while the rest of the step is built | The longest chain went from 20 launches to 15. A launch costs only 1.8 µs, so this is worth about 1.5% |
| A cheaper test of each draft: a short sorted list for top-p before any full sort, and the draft model's next input sent before logging | 2 to 3%, measured together with a shortlist we later dropped |
| All of a round's drafts drawn in one GPU pass and read back once | Fewer trips between the CPU and the GPU. Not timed on its own |
| Making a model split over two Macs work in mlx-serve: weights wired into memory while loading, the prompt cache kept on the second Mac as well, and the cache's memory counted right (mlx-serve gave it none for a split model) | The prompt cache works on two Macs |
| Giving back a finished request's reserved memory. This is a bug in mlx-serve itself | Before, a long prompt could wait forever behind one long answer. Three agents' three turns took 122 s, where they had been stuck for over 200 |
| Counting the draft model at its 4,096-token window, moving saved conversations back instead of copying them, and leaving conversations in use out of the idle budget | Part of the memory fix above |
| Running on one 512 GB Mac (`ergo.sh solo`) | Same answers on a tiny test model. Nobody has run it on a 512 GB Mac yet |

## Added on December 8 and 9

After the speeds above were measured, we added switches to measure the draft model. These are ours unless it says otherwise. They're off by default and change nothing when off. We also tried changes to how memory is shared between agents, and took them out again: see [What didn't help](https://github.com/jcscocca/lobotomAI-experiments/tree/main/ergo-1.1t-two-mac-studios#what-didnt-help).

| Change | What it's for |
| --- | --- |
| The draft odds log (`ERGO_DSPARK_LOG=1`): Ergo's and the draft model's odds for every checked draft | Asked for by two outside reviewers of [our drafting note](https://github.com/jcscocca/lobotomAI-experiments/blob/main/ergo-1.1t-two-mac-studios/drafting.md), after a block-verification proposal ([mlx-serve PR 1618](https://github.com/ddalcu/mlx-serve/pull/1618), and vLLM's setup for Ergo) was raised. It showed block verification would add 0.04% with thinking off and 0.51% with it on |
| The round clock (`ERGO_ROUND_CLOCK`): every millisecond between two writing steps counted in one phase, such as drafting, checking or waiting for a prompt | To find where the time in a round goes. Earlier logs left 3 to 6 ms a round unaccounted for. It found under 1 to 2 ms between rounds: the check is 108 to 156 ms of a four-agent round, drafting 12 to 20 and accepting 4.5 to 8. Nothing hidden |
| The draft model's temperature and floor (`ERGO_DSPARK_TEMP`, `ERGO_DSPARK_FLOOR`; defaults 1.0 and 0.3%) | To try sharper or flatter drafts, as both reviewers suggested. The floor drops any token less likely than that share of the draft model's likeliest one. Only a sharper draft model helped: at 0.7 or 0.8, 2 to 3% more while thinking and 1 to 2% on answers. Ergo's answers keep the same odds, since every draft is still checked. Short agent turns were mixed, from 7% slower to 4% faster in [the second run](https://github.com/jcscocca/lobotomAI-experiments/blob/main/ergo-1.1t-two-mac-studios/drafting.md#what-we-found-december-9), since the setting changes what gets written; we didn't settle that. It isn't on by default; [RUNNING.md](RUNNING.md#good-to-know) says how to turn it on. A looser or stricter floor, Ergo's own top-p, and the full vocabulary made no difference or were slower |
| The branch log (`ERGO_DSPARK_BRANCH_LOG`): for every drafted position the check reaches, what a second candidate would have added | To see whether checking two candidates at uncertain positions would pay, as a reviewer asked. It adds no draws, so the text is unchanged. It doesn't pay: the best rule recovers 0.21 tokens per extra row while thinking, against the 0.32 a row costs, and 0.33 against 0.46 on answers |
| An empty `ERGO_DSPARK_VOCAB` | Drafts from all tokens, as when it isn't set. Before, it crashed |

The patch also has more timing for prompt reads and the experts, and two switches for where the prompt path's 64-row tiles begin (`ERGO_TFQ_PROMPT_ROWS`, `ERGO_TFQ_PROMPT_64_ROWS`). Their defaults keep the behaviour above.

Licenses are in [NOTICE](NOTICE).
