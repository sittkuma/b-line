# B-Line on Panther Lake (Arc B390 integrated graphics)

<sub>B-Line, built on Niluthon's Xenithium.</sub>

Qwen4-35B-A3B (the B-Line int4 pack) runs on one Panther Lake laptop / mini-PC GPU: Intel Core Ultra X7 358H and
Ultra 7 366H, Arc B390 (12 Xe3 cores, 96 CUs, 2.5 GHz), integrated, sharing the system's LPDDR5 memory. It is one card,
`--tp 1`. Discrete Arc cards are not affected by anything on this page.

## What is different on an integrated GPU

| | on a discrete card | on Arc B390 (`ZE_DEVICE_PROPERTY_FLAG_INTEGRATED`) |
| --- | --- | --- |
| Free memory | sysman reads the card's VRAM | there is no device-local memory; budgets come from `/proc/meminfo` MemAvailable (at most Level Zero's total, less what the server holds) less `XEN_IGPU_MARGIN_GIB` (default 4.0) |
| Decode dense matrices | `streamed` hint (past L2), +2 % on B70 | matrices over 4 MiB keep the default hint: `streamed` reads them at 60-80 % of the 113.5 GB/s read ceiling, through L2 at 96-99 % |
| Prefill HC mixer | one call per chunk | 512-row parts (`hc_mixer_rows_part`, the same bits) so the normed rows stay in cache; `XEN_PF_HC_PART=<rows>` overrides, 0 = one call |

None of these change a value: the integrated path gives the same tokens and logprobs as the same build would with the
discrete card's choices.

## Build

The engine builds ahead of time for the B390 with `-DXENITHIUM_SYCL_DEVICE=ptl-h`. We build and run in a container
(no oneAPI on the host): `intel/omix:0.5.0-devel-ubuntu24.04` (oneAPI 2026.2 and the compute runtime) with oneDNN added
(`intel-oneapi-dnnl-devel-2026.1`).

```sh
RGID=$(getent group render | cut -d: -f3)    # the numeric gid: the image has no 'render' group
docker run --rm -v $PWD:/work -w /work <image> bash -lc '
  source scripts/oneapi-env.sh
  cmake -S . -B build-ptl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_SYCL_DEVICE=ptl-h
  ninja -C build-ptl xenithium-server xenithium-bench'
```

## Run

```sh
docker run -d --device /dev/dri --group-add $RGID --network host -e XEN_PLE_RESIDENT=0 \
  -v $PWD:/work -v /path/to/models:/models:ro -w /work <image> bash -lc '
  source scripts/oneapi-env.sh
  exec build-ptl/xenithium-server --model /models/Qwen4-35B-A3B-B-Line-int4 --tp 1 --card 0 --slots 1 \
    --context 40960 --kv-pool-tokens 40960 --kv int8-v4 --host 127.0.0.1 --port 8080 \
    --mtp /models/Qwen4-35B-A3B-B-Line-int4/runtime/mtp-int4-vhead --drafter 1 --mtp-depth 2'
```

- **Memory:** the whole model, the KV pool and the desktop share one pool of system memory (about 61 GiB usable on a
  64 GB machine). Keep `XEN_PLE_RESIDENT=0` (the engram table stays on disk instead of 21 GB of host RAM) and size the
  context to what you need. The server prints its estimate once: `l0: integrated GPU ...: budgets from MemAvailable ...`.
  MemAvailable drops as pages are touched, not when Level Zero allocates them, so an allocation not yet written (a
  fresh KV pool) is not in a later reading; the margin covers that. Raise `XEN_IGPU_MARGIN_GIB` if the desktop needs
  more room, or give `--kv-pool-tokens` / `--context` explicitly.
- **MTP depth 2:** `--mtp-depth 2` is 6-10 % faster than the default 3 on B390 (the step is bandwidth-bound and a third
  draft is accepted too rarely to pay for itself). Drafting is lossless: the same tokens as without it at temperature 0.
- **DFlash2:** `--drafter 1 --drafter-model <Qwen4-35B-A3B-Dflash2> --drafter-feat-tap 1` instead of `--mtp`.

## Measured

`xenithium-bench run --suite quick` (model-card sampling: T 0.7, top-p 0.95, top-k 20; seed 1), one slot,
`--context 40960 --kv int8-v4`, Core Ultra X7 358H with 64 GB LPDDR5, kernel 7.0.0-44, `intel/omix:0.5.0` runtime.
Upstream main with #84-#86, then with #87 too. Each leg is a fresh server; legs ran in the order A B B A, and the kernel log showed no GPU fault or reset across them.

| | decode, benchmark mix | agentic mix | prefill 2K / 8K / 32K tok/s | decode at 32K depth |
| --- | --- | --- | --- | --- |
| #84-#86, no drafter | 28.2 tok/s | 28.1 | 2,141 / 2,238 / 2,178 | 27.8 |
| + #87 (iGPU tuning), no drafter | 33.8 | 33.8 | 2,270 / 2,359 / 2,336 | 33.1 |
| #84-#86, MTP depth 2 | 48.5 | 47.7 | 2,090 / 2,159 / 2,134 | 49.2 |
| + #87, MTP depth 2 | **55.6** | 55.2 | 2,172 / 2,270 / 2,238 | 56.4 |

MTP accepts 2.2 tokens per step on this mix. TTFT for the short category prompts is 114-162 ms.

## Muse-Glimmer-1.5-30B

The W4-g32 pack with Meta's INT4 QAT g256 overlay on oneDNN (`XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1
XEN_MUSE_QAT_ONEDNN=1 XEN_MUSE_QAT_DIR=...`), `--tp 1 --slots 1 --kv int8 --draft-vocab 0`, uses about 25 GiB.
Decode is 7.9 tok/s without a drafter (129 ms per step against 120 ms for the 13.7 GB the step reads). With the
DBlaze-P8 drafter, `--drafter-int4 1 --drafter-wide 15 --drafter-tree 7 --drafter-tree-wide 31` was the fastest of
the tree widths 7 / 15 / 23 / 31 (33-58 tok/s greedy on four chat prompts). `--draft-vocab 98304` / `32768` and
`--copy-lookup 1` were slower.

- **`XEN_MUSE_QAT_CORR_FUSE=1`** (numerics switch, off by default, TP1): the gate | up projection runs its QAT main
  matmul alone and the swiglu prequant adds the g256 correction (rs . corr, fp32) itself, instead of a second oneDNN
  matmul that reads and writes the whole fp32 [rows][2 x 19968] output again. That pass is bandwidth-bound and costs
  about 10 % of a B390 prefill; on B70 (5x the bandwidth) it is cheap and the switch is slightly slower (4K TTFT 1.33 -> 1.38 s), so keep it off there.

  | B390, `bline-server`, 256 out, legs A B B A | 4K TTFT | 32K TTFT | decode |
  | --- | --- | --- | --- |
  | off (temp 0 / 0.7) | 4.26 / 4.26 s, 4.27 / 4.26 s | 36.17 / 36.13 s, 36.10 / 36.06 s | 7.4-7.8 tok/s |
  | on (temp 0 / 0.7) | 3.87 / 3.86 s, 3.87 / 3.87 s | 33.35 / 33.51 s, 33.65 / 33.69 s | 7.5-7.7 tok/s |

  The correction's sum runs in another order, so logits move: teacher-forced on the ten
  `tools/muse-forward/prompts.tsv` prompts (748 rows, full vocabulary), KL(main || switch) is 1.45e-3 mean, 1.6e-2
  p99, top-1 739/748. Against the CPU reference (`xenithium-muse-forward`, the INT4 checkpoint) it is 3.64e-3 with the
  switch and 3.36e-3 without, top-1 733 and 734 of 748.

## Dory 2.0 (4B), with Podman (Fedora Silverblue and other immutable hosts)

`scripts/b390-dory2.sh` builds the engine for the B390 in a container and serves Dory 2.0 from it. The host needs only
`podman`, the `xe` kernel driver and `/dev/dri`: nothing is layered with rpm-ostree and no root is needed.

```sh
scripts/b390-dory2.sh check      # the host has a render node this user can open, and the xe driver
scripts/b390-dory2.sh build      # the image localhost/bline-b390 (oneAPI, then the engine for ptl-h)
scripts/b390-dory2.sh fetch      # Q8_0 (4.07 GiB) to ~/models/dory2-4b
scripts/b390-dory2.sh serve      # http://127.0.0.1:8000/v1, this machine only; Ctrl-C stops it
```

- `PACK=W4_G32-Q8` before `fetch` and `serve` picks the 2.69 GiB pack: less memory read per token, so faster, and less
  exact (KL 0.04371 against 0.00078).
- `PACK=Q8_0-abliterated` before `fetch` and `serve` picks Dory 2.0 with its refusals removed
  ([javiermtinez/…-BF16-abliterated](https://huggingface.co/javiermtinez/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-abliterated), not by
  NVIDIA). `fetch` downloads the unquantized checkpoint (8.2 GB, deleted afterwards), and `scripts/pack-dory2.py` makes a
  Q8_0 pack of 4.4 GB from it: same size, speed and settings as `Q8_0`. A GGUF file cannot be loaded.
- `serve` runs one slot, the full 262,144-token context and int8 KV, without self-drafting: about 8 GiB by calculation
  (Q8_0 weights 4.1, KV 3.05, states and scratch 0.5). `serve --kv int4` takes 1.2 GiB off, `serve --context 65536` 2.3 GiB.
  `serve --dory-loop-draft 1` turns self-drafting on: 3 GiB more for its own KV cache, a slower read of every prompt, and
  faster writing with four loops only (table below). Arguments
  after `serve` go to the server and win, e.g. `serve --context 131072` or `serve --dory-loops 1`
  (one loop instead of four: about twice the speed on B70, a weaker model). KV memory is slots x context.
- `serve --ui` also opens `scripts/ui/dory.html` once the server is ready, a small chat page: loops 1-4 and thinking
  (off, efficient, full, with an optional limit) per message, instructions, images when the server runs with vision, and
  the speed of every reply. It is one local file and talks to 127.0.0.1 only.
- `"dory_loops": 1..4` in a request sets the loops of that request (up to `--dory-loops`; `/v1/models` reports the most as
  `max_loops`). It needs `--slots 1`. One loop runs without self-drafting: the draft pass is that same single loop.
- Dory's template knows three thinking modes: off (`"chat_template_kwargs": {"enable_thinking": false}`), efficient
  (`"reasoning_effort": "medium"`) and full. Other efforts, `low` included, think in full. `serve` passes
  `--thinking-budget 32768`, so a request can set its own limit with `"thinking_token_budget": N`.
- **The last conversation stays in memory** until another one replaces it: the next question of the same conversation reads
  only what is new, with no time limit. This needs `--slots 1`, the same number of loops as the question before, and no
  vision or Engram graft. It costs a few hundred MiB of RAM for snapshots of the recurrent states (at most 8 are kept);
  the KV cache stays where it is. The reply is continued as it was written (`--prefix-live 1`), so later words can differ
  slightly from a run that reads everything again; `serve --prefix-live 0` reads each reply again, `serve --prefix-cache 0`
  everything. `scripts/bench-dory.py --follow-up` checks it on this machine.
- `JOBS=N` before `build` sets the parallel jobs (default 4, for 32 GB of memory).
- On an integrated GPU the engine reads trunk matrices over 4 MiB through L2, as for the models above;
  `XEN_DORY2_DENSE_STREAM=1` restores the discrete card's reads for a comparison.

- The B390 also draws the desktop, which can freeze for a moment while the model generates. `serve` therefore sets
  `XEN_QUEUE_PRIORITY=low` (`XEN_QUEUE_PRIORITY=normal` before `serve` turns that off). On the laptop below the
  desktop stayed responsive with it, where a window switch took about half a second without it.

**Long prompts** (Q8_0, int8 KV, low priority, one run each; three codes hidden at 10 %, 50 % and 90 % of the text, all
found in every run). "Split" = the split decode attention for Dory's three Q-heads per KV head, and for the verify step:

| prompt | loops | reading | writing |
| --- | --- | --- | --- |
| 16,151 tokens | 4, with drafts, before split | 154 tok/s (105 s) | 4.9 tok/s |
| 16,088 tokens | 4, with drafts, split | 156 tok/s (103 s) | 9.2 tok/s |
| 64,863 tokens | 1, before split | 255 tok/s (254 s) | 14.9 tok/s |

**Benchmark:** `scripts/bench-dory.py --both-drafts` measures this machine: speed and long texts (16K, 32K, 65K tokens) for 1, 2
and 4 loops with and without drafting, and 48 questions that the script checks itself. It starts and stops the server; stop
yours first. An interrupted run carries on with `--out DIR`; `--quick` is a short version for a running server.

**Evaluation:** `scripts/eval-dory.py` asks a running server questions from twelve public benchmarks (maths, logic, knowledge, code,
function calls, following instructions, German) for as long as `--hours` says, and reports what the model is good at. The code
it writes runs only in a Podman container without network. `--help` lists the tests and what the scores can and cannot say.
An answer gets up to 2500 tokens, with `--thinking medium` 15000 and with `full` 30000; the server ends the thinking after
two thirds of them (`thinking_token_budget`), and the report counts how often it had to.

**Loops and drafting** (`bench-dory.py`, Q8_0, int8 KV, low priority; 48 questions, asked with drafting on; one run):

| loops | questions right | fact pairs, 16K / 32K | drafts | writing, short / 16K / 32K tok/s | reading, 16K / 32K tok/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 37 | 0/3, 0/3 | not used | 19.1 / 18.4 / 17.7 | 532 / 398 |
| 2 | 43 | 2/3, 3/3 | off | 13.7 / 13.1 / 12.3 | 362 / 269 |
| 2 | | 2/3, 3/3 | on | 13.7 / 11.9 / 10.8 | 217 / 160 |
| 4 | 45 | 2/3, 3/3 | off | 8.7 / 8.3 / 7.9 | 220 / 163 |
| 4 | | 2/3, 3/3 | on | 10.7 / 8.8 / 8.5 | 153 / 116 |

None of six texts was the same letter for letter with and without drafting: the two ways round differently.

### From the GNOME top bar

`scripts/install-dory-gnome.sh` (on the host, after `build` and `fetch`) installs a GNOME extension and the user service
`bline-dory2.service`, which runs `scripts/b390-dory2.sh serve` from this checkout. Log out and in once after installing.

- **Super+J** opens a small question window from anywhere; the shortcut is in the extension's settings. A question asked
  while the server is off starts it and waits for the model. Closing the window does not end an answer: a notification
  says when it is there.
- The top-bar menu starts and stops the server (also one started in a terminal), sets loops and thinking, and opens the
  chat page. The server's log: `journalctl --user -u bline-dory2 -e`.
- `~/.config/bline-dory2.env` holds the server's settings (`PACK`, `MODELS`, and `SERVE_ARGS` for more server arguments).
- Another assistant (an agent, or Dory with tools) is a class in `gnome-extension/dory@sittkuma.github.io/assistants.js`;
  its comment says what the window needs from it.

Tested in GNOME Shell 50.1 against a mock server and a mock systemd (keyboard, answers, start, stop, failures); the parts
without GNOME have `node tests/install/test-gnome-dory.mjs`.

**Status:** runs on a Core Ultra X7 358H with 32 GB (Fedora, kernel 7.3.8): Q8_0 with `--dory-loop-draft 1`, a 65,536-token
context and int4 KV wrote 400 tokens in 32.6 s, 12.3 tok/s with the short prompt included (one run,
normal priority). With low priority, the 262,144-token context and int8 KV the same prompt ran at 11.9 tok/s
(one run; 10.0 for the first request after a start). Both runs sampled at temperature 1, so their texts and accepted drafts differ: not a clean comparison.

## Not supported yet

- More than one slot has not been measured on B390.
- `XEN_QSA_PF_XMX` (the XMX QSA prefill) stays off on B390 as everywhere: against the default path it measures KL
  0.15 / top-1 87 % on our 36K-position text, but so does `XEN_QSA_PF_TILES=1` (the decode tiling, no XMX), so the
  number is how far two valid roundings of the QSA prefill drift apart on this model, not an XMX fault. It has not
  passed a KL gate against the reference model yet.
- Tests that need two devices (`wire`) are skipped; `moe` fails on B390 exactly as on B70 (W8 1-bit differences,
  pre-existing).
