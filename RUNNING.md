# Building and running it

This puts all of Ergo, at about 3 bits, on two Macs joined by a Thunderbolt cable. It's a research build, tested on one pair of machines. [Stopping it](#stopping-it) has the right order to stop the Macs in.

## What you need

- **Two Macs with an M5 Ultra and 256 GB each.** We used 64-core Mac Studios on macOS 27.2. Nothing else has been tried.
- **A Thunderbolt 5 cable, or two, with RDMA on.** RDMA lets one Mac write straight into the other's memory. Two cables read prompts about 11% faster (691 to 765 tok/s). On each Mac:
  1. Restart into Recovery, open Terminal, run `rdma_ctl enable`, and restart.
  2. In System Settings > Network, remove Thunderbolt Bridge. Give the port a manual address: `10.0.1.1` on the first Mac and `10.0.1.2` on the second, with subnet mask `255.255.255.0`.
  3. Run `ibv_devinfo`. The port's device, such as `rdma_en3`, should say `PORT_ACTIVE`.
  4. For a second cable, give its port `10.0.2.1` and `10.0.2.2` the same way.
- **Disk:** the first Mac prepares the model, and needs about 1.1 TB free for it: 464 GB (432 GiB) of downloads, and both halves of about 333 GB each (109 GB of each is downloaded in step 2). Afterwards each Mac keeps one half, and you can delete the downloads.
- **Python 3.9 or later with numpy, and the Hugging Face CLI** (`hf`), on the first Mac: `pip3 install numpy huggingface_hub`.
- **A Mac to build on,** which can be one of these: Xcode 26.2 or later with its Metal Toolchain, and Homebrew. We used Xcode 27.2.

## 1. Build the server

```sh
git clone https://github.com/jcscocca/Ergorithm
git clone https://github.com/ddalcu/mlx-serve
cd mlx-serve
git checkout 89fa01a9
git submodule update --init
brew install cmake webp
git apply --whitespace=nowarn ../Ergorithm/patches/mlx-serve-ergo.patch
./scripts/fetch-zig.sh
./scripts/build-mlx.sh
.zig-toolchain/zig build -Doptimize=ReleaseFast
sh ../Ergorithm/tools/bundle.sh . ../mlx-serve-ergo
```

If `build-mlx.sh` says the Metal compiler is missing, run `xcodebuild -downloadComponent MetalToolchain`.

On **both** Macs, make a folder `~/ergo` with the contents of `tools/` and the `mlx-serve-ergo` folder. Copy `ergo.env.example` to `ergo.env` there and set the two values. With two cables, `DEVICE` is both ports' devices: `rdma_en3,rdma_en4`.

## 2. Prepare the model

Do all of this on the first Mac, in a folder with about 1.1 TB free. It writes both halves, then you copy the second half over.

```sh
hf download TensorFold/Ergo-TFQ-3.00 --revision 943162395da33b15f46ab2262e2e5868095d5206 --local-dir Ergo-TFQ-3.00
hf download Amazon-FMR/Ergo-dspark --revision dd6ea892381880c614a3b6167efb37ebd6dc781f --local-dir Ergo-dspark
python3 ~/ergo/split_tfq.py --input Ergo-TFQ-3.00 --rank 0/2 --experts whole --out half-0
python3 ~/ergo/split_tfq.py --input Ergo-TFQ-3.00 --rank 1/2 --experts whole --out half-1
python3 ~/ergo/shared_balance.py half-0 half-1
python3 ~/ergo/dspark_pack.py --draft Ergo-dspark --ergo Ergo-TFQ-3.00 --out ergo-dspark
python3 ~/ergo/draft_vocab.py --ergo Ergo-TFQ-3.00 --out draft-vocab.json
```

Then the part that skips zeros. It's optional, and worth about 12 tok/s with drafting. It needs `neuron-order.bin` (132 MB), which says which of Ergo's neurons each of Ciru's is, since Ciru's are stored in another order. Get it from this repository's [releases](https://github.com/jcscocca/Ergorithm/releases), where it comes with the Amazon Ergo Open-Weights License, since it's made from Ergo's weights. Its SHA-256 is `0043fd8b46e24df4821e9282dd7dda2f70a03ac2bf09073a8e9df2cca450dde0` (`shasum -a 256 neuron-order.bin`). Or make it yourself, which takes hours and needs scipy too:

```sh
python3 ~/ergo/neuron_order.py --work order-work --out neuron-order.bin
```

It matches each of Ciru's neurons to Amazon's by what it writes, and downloads only the parts it needs: about 218 GB from Ciru's Ergo and 72 GB from [Amazon's own release](https://huggingface.co/Amazon-FMR/Ergo). It picks up where it left off if it's stopped, and keeps only its results, not the downloads. We checked it against our file on experts from layers 1, 40 and 63: every neuron the same.

Each of these downloads 109 GB and picks up where it left off if it's stopped:

```sh
python3 ~/ergo/sparse_down.py --rank 0/2 --order neuron-order.bin --out half-0/ergo-sparse-down.ergo
python3 ~/ergo/sparse_down.py --rank 1/2 --order neuron-order.bin --out half-1/ergo-sparse-down.ergo
```

Copy `half-1` (about 333 GB) to the second Mac. Over the Thunderbolt cable, with Remote Login on in the second Mac's System Settings > General > Sharing, and its user name in place of `you`. First run `mkdir -p ~/ergo/models` on the second Mac, then on the first:

```sh
rsync -a --progress half-1/ you@10.0.1.2:ergo/models/ergo-3bit/
```

An external SSD works too. Then move the rest into place on the first Mac. The folder must be called `ergo-3bit` on both:

| | First Mac | Second Mac |
| --- | --- | --- |
| `~/ergo/models/ergo-3bit` | `half-0` | `half-1` |
| `~/ergo/ergo-dspark` | `ergo-dspark` | (nothing) |
| `~/ergo/draft-vocab.json` | `draft-vocab.json` | (nothing) |

## 3. Start it

On both Macs, let the GPU use more memory. This lasts until a restart, and leaves macOS about 8 GB, so close everything else:

```sh
sudo sysctl iogpu.wired_limit_mb=253952
```

On the first Mac:

```sh
sh ~/ergo/ergo.sh host
```

On the second, in a window you leave open:

```sh
sh ~/ergo/ergo.sh worker
```

Wait until the second says `worker: joined`, then, on the first again, ask it something. The first answer waits for the model to load, about a minute:

```sh
sh ~/ergo/ergo.sh ask "Write a haiku about memory bandwidth."
```

It's an OpenAI-compatible server at `http://127.0.0.1:8091/v1`, model `ergo-3bit`. Send `"enable_thinking": true` for reasoning. To time it, with drafting as it's set up (`DRAFTER=` in `ergo.env` turns it off):

```sh
python3 ~/ergo/measure.py http://127.0.0.1:8091 ergo-3bit
```

In two runs on ours, it got 65 to 68 tok/s for one request and 75 to 78 for two, or 34 and 49 to 52 without drafting. With `--think`, 47 to 51 and 60 to 63, or 32 and 51 without. It samples as Ergo does, without a fixed seed, so runs differ by a few tok/s. It's a quick check, with three prompts one at a time and then three pairs. The README's speed table came from `agents.py`: 1, 2 and 4 agents writing code nonstop for 90 seconds each, thinking off and then on, about 12 minutes in all:

```sh
python3 ~/ergo/agents.py http://127.0.0.1:8091 ergo-3bit mine
```

## One 512 GB Mac

**Nobody has run this yet**, since we don't have one. It gives the same answers on a tiny test model, and we timed 30 of Ergo's 64 layers on one of our Macs. Going by that, and with drafting, an M5 Ultra should write about 50 tok/s, think at 32 and read prompts at 480, with about 422 GiB loaded.

Build the server as in step 1. You need 452 GB of disk besides the downloads. Then, in place of step 2, get `neuron-order.bin` as step 2 says (from the releases page, or with `neuron_order.py`), and run:

```sh
hf download TensorFold/Ergo-TFQ-3.00 --revision 943162395da33b15f46ab2262e2e5868095d5206 --local-dir Ergo-TFQ-3.00
hf download Amazon-FMR/Ergo-dspark --revision dd6ea892381880c614a3b6167efb37ebd6dc781f --local-dir Ergo-dspark
python3 ~/ergo/split_tfq.py --input Ergo-TFQ-3.00 --experts whole --no-down --out ergo-3bit
python3 ~/ergo/dspark_pack.py --draft Ergo-dspark --ergo Ergo-TFQ-3.00 --out ergo-dspark
python3 ~/ergo/draft_vocab.py --ergo Ergo-TFQ-3.00 --out draft-vocab.json
python3 ~/ergo/sparse_down.py --rank 0/1 --order neuron-order.bin --out ergo-3bit/ergo-sparse-down.ergo
```

The last one downloads 218 GB, and isn't optional here. Move the folders into place as on the first Mac above, then:

```sh
sudo sysctl iogpu.wired_limit_mb=507904
sh ~/ergo/ergo.sh solo
```

## Stopping it

Run `ergo.sh stop` on each Mac: **first on the first Mac, when it isn't answering anything, then on the second.**

```sh
sh ~/ergo/ergo.sh stop
```

The first Mac hands the second its work. Stopped while it's idle, it has nothing in flight on the cable, and the second Mac sees it leave and ends too, often before you get to it. Stopping the second Mac first, or either one mid-answer, leaves the other waiting on the cable for a sum that won't come. It now gives up on its own, but an orderly stop is quicker and safer. On the second Mac, run `stop` in another window, since the worker holds the one it started in.

If it says a server hasn't stopped yet, wait a minute and run it again rather than killing it.

If one Mac's server quits or freezes in the middle of an answer, the other's ends too and frees its memory: within seconds if it quit, or about a minute if it froze. The request gets an error. Start both again. We tested this by killing and freezing each server during answers and prompts, but not by unplugging the cable or cutting the power.

## If it goes quiet

**It's most likely writing a long tool call.** The server sends a tool call only once it's whole, so an agent writing a large file sees nothing but keepalives meanwhile. One of ours was 10,311 tokens and took three and a half minutes.

**Look at the first Mac's log,** `~/ergo/run/host.log`. While Ergo reads or writes, it adds a line like `[dist] working: 276 steps in the last 30 s` about every 30 seconds. If they're still coming, leave it alone.

**If one Mac stops responding,** the other gives up after about a minute and the request ends with an error. Start both again.

**If a request is open, those lines have stopped for two minutes and neither server has ended,** it's stuck. Run this on each Mac before stopping anything, since a restart overwrites the log:

```sh
sh ~/ergo/ergo.sh dump
```

It saves what that server is doing to a file in `~/ergo/run` and changes nothing. Then stop both as above and start them again, and please open an issue with the two files. The first Mac's holds the end of its log, so read it before you share it.

## Good to know

- **Security:** while the Macs are connecting, the first one listens on its Thunderbolt address with no password. Use addresses that exist only on that cable. The server itself listens only on the first Mac; to reach it from elsewhere, use an SSH tunnel.
- **Settings:** `ergo.sh` has the ones behind our numbers. If you change one, change it on both Macs. If the Macs differ on a setting that changes what they send each other, the model won't load, and each lists its own values: the first in `~/ergo/run/host.log`, the second in its window. `DRAFTER=` (empty) in `ergo.env` turns drafting off.
- **Four requests at once** is the most it takes. A fifth waits.
- **Context:** 128K tokens. We tested four conversations of 102K to 119K at once.
- **Memory:** about 227 GiB of GPU memory on each Mac, and up to 233 GiB with those four long conversations.
- **Other languages:** to draft faster, the draft model only guesses tokens used in English, code and symbols. Ergo can still write anything. If you mostly use another language, delete `draft-vocab.json`.
- **Long conversations:** memory holds one or two of 100,000 tokens between turns, and reading one again takes two minutes. `DISK=40GB` in `ergo.env` on the first Mac keeps them on the SSD of both Macs until the server stops, and a turn then starts within seconds. `host agents`, below, sets it.
- **Several agents at once:** start the first Mac with `sh ~/ergo/ergo.sh host agents`. The second starts as usual. It sets two things, and a `CHUNK` or `DISK` line in `ergo.env` on the first Mac overrides either:
  - **`CHUNK=2048`** reads prompts 2,048 tokens at a time instead of 4,096. On a replay of real four-agent work it finished about 9% sooner, because each agent waits less while another's prompt is read. One request reading a long prompt alone is about 5% slower. The model's answers are the same either way.
  - **`DISK=40GB`** keeps conversations that no longer fit in memory on the SSD, up to about 40 GB on each Mac. It saves nothing that would leave less than 10 GB free.
- **A sharper draft model:** a line `export ERGO_DSPARK_TEMP=0.8` in `ergo.env` on both Macs gives 2 to 3% more while thinking and 1 to 2% on answers; short agent turns were mixed. Ergo's answers keep the same odds. It's off by default because we found it on the last day.
- **Newer mlx-serve fixes aren't in the patch.** It's against `89fa01a9`. Since then mlx-serve has fixed several things in code we use:
  - **A truncated model file:** it now fails by name instead of crashing ([#1595](https://github.com/ddalcu/mlx-serve/pull/1595)).
  - **Saved conversations:** they're written to the SSD before the model unloads ([#1557](https://github.com/ddalcu/mlx-serve/pull/1557)).
  - **Early requests:** `/health` says "warming" until start-up timing ends ([#1543](https://github.com/ddalcu/mlx-serve/pull/1543)).
  - **A second Mac that leaves:** it now ends the other's wait ([#1559](https://github.com/ddalcu/mlx-serve/pull/1559)); our patch handles that its own way, as [Stopping it](#stopping-it) says.
  - **Drafts past the end of text:** they could be saved into the conversation ([#1608](https://github.com/ddalcu/mlx-serve/pull/1608)). Ergo's drafting checks for the end before keeping a draft, and the patch has a test for it.
