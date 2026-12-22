# Ergorithm: setup, measurements and results

## Setup

- **Model:** [TensorFold/Ergo-TFQ-3.00](https://huggingface.co/TensorFold/Ergo-TFQ-3.00), 426 GiB: the experts at about 3 bits. We run everything else at 8 bits.
- **Half of the experts' weights**, for writing, come from [Ciru's Ergo](https://huggingface.co/ciruai/M5-Ultra-512-CVQ-Amazon-Ergo-1.1T), which stores them so that zeros can be skipped. They're also about 3 bits.
- **Draft model:** Amazon's DSpark drafter for Ergo, five layers, at 4 bits. [More on it](../DRAFTING.md).
- **Machines:** two Mac Studios, M5 Ultra with 64 GPU cores and 256 GB each, macOS 27.2, two Thunderbolt 5 cables with RDMA (one works too). The GPU's wired-memory limit is raised to 248 GiB; the model uses about 227.
- **Software:** [mlx-serve](https://github.com/ddalcu/mlx-serve) at `v26.12.6` with our patch.
- **Context:** 128K tokens, with the conversation's memory (KV) at half precision.
- **How it's split:** each Mac holds 128 whole experts of every layer, and half of the attention, the shared expert and the output head.

**Words used here:**

- **Sums:** each Mac works out its part of every layer, and the two add their parts together. The partial results they send each other over the cable are the sums.
- **RDMA:** remote direct memory access. One Mac writes straight into the other's memory over Thunderbolt, without the usual networking in between.
- **Wired memory:** memory that macOS keeps in place for the GPU and never swaps out. macOS caps it, and we raise the cap.
- **Shared expert:** besides the eight experts picked for each token, Ergo has one expert that every token uses.
- **Output head:** the last step, which turns Ergo's state into odds for each of its 262,144 tokens.
- **Top-p:** Ergo picks only from its likeliest tokens that together make up that share of the odds, here 99%.
- **Causal:** each draft position sees only the ones before it.
- **Tensor units:** the parts of the M5's GPU built for multiplying blocks of numbers. They read prompts fastest.

## How things were measured

- **Sampling:** Ergo's own settings, temperature 1.0 and top-p 0.99. Greedy numbers flatter drafting.
- **Speed:** several replies of 500 to 2,000 tokens. They vary by a few percent from run to run, because the text does. Costs per step repeat to within 1%, so those decided what to keep.
- **Quality:** long pages written from short prompts with thinking on, up to about 60,000 tokens each, then used in a browser. Long prompts had nine planted facts and six questions, three of which need two of the facts.
- **Exactness:** every change is either the same to rounding, or had to leave the next-token probabilities about as close to the reference as before. Ciru's weights were compared with Amazon's release on 55,700 tokens of its own writing: closer than the ones they replaced while thinking, by 0.0145 nats a token (± 0.003), and level on answers. Drafting uses exact speculative sampling, so it keeps the odds it checks against. Those checks add up across the two Macs at 12 bits, which keeps the odds about as close to full precision as before (0.0155 off, against 0.0146).

## Results

| What was added | Drafting | One request | Two, total | Prompts |
| --- | --- | --- | --- | --- |
| Half of each expert on each Mac | no | 23.7 | 30.8 | 247 |
| Whole experts on each Mac | no | 23.3 | 32.5 | 524 |
| A faster output head for several tokens at once | no | 25.6 | 35.5 | 565 |
| Drafting, up to 4 tokens | one request only | 39.1 | 35.8 | 559 |
| The shared expert split by each step's load | one request only | 42.0 | 38.2 | 571 |
| A causal draft block, up to 7 tokens | one request only | 48.3 | 38.1 | 571 |
| Two requests drafted and checked together, 12-bit sums for prompts | yes | 47.9 | 47.4 | 690 |
| 12-bit sums for checking drafts, a steadier drafting policy | yes | 50.9 | 54.2 | 691 |
| Both requests' drafts made in one pass, checks of up to 16 tokens | yes | 49.4 | 59.0 | 691 |
| Checks started earlier, drafts drawn without a sort | yes | 51.9 | 60.4 | 690 |
| A second cable, and sums sent while the GPU works | yes | 52.6 | 61.4 | 796 |
| Skipping the experts' zeros | yes | 64.7 | 75.1 | 788 |
| Cheaper drafts, and faster long conversations | yes | 64.8 | 79.5 | 788 |
| Faster small steps, and prompts read 4,096 tokens at a time | yes | **70** | **81** | **825** |

These are ordinary answers, mostly web pages, with thinking off. With thinking on:

| | Early on, without drafting | With drafting | Drafting, and skipping zeros | Now, with drafting |
| --- | --- | --- | --- | --- |
| One request | 26 | 34.7 | 44.4 | **46** |
| Two, total | 38 | 43.9 | not measured | **60** |
| Four, total | not measured | not measured | not measured | **73** |

## Limits of this write-up

- One pair of Macs, and at most three runs of most tests.
- Twelve bug fixes are few, and the same eight jobs scored anywhere from 5 to 8 of 8 between runs, so they can't tell 3 bits from the full model.
- The quality check is small: 33 pages from about 17 prompts, and 2 failed. Both failures were the same slip in the styling: an empty error box, meant to stay hidden, was shown over the whole page (a solar system, and the neon city above). Apart from the 12 bug fixes, it says nothing about long work in a real codebase.
- The 12 newest pages were written on December 8, on that morning's build. The 21 older ones came from earlier builds, 17 of them from before zero-skipping went in. Nothing later changes the answers except by rounding.
