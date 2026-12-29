# NemoChonk native engine, FITQ2 fork

This is [nemochonk-engine](https://github.com/BeebroxAI/nemochonk-engine) P45 with support for FITQ2 weights.

> **Experimental.** The full model runs with FITQ2 on the machine described below. It is faster than EXL3 there with
> long prompts, one chat and two chats. The lead is about 9% with one chat and 16% with two, but EXL3 was measured without the newest change, see below. Prompts of up to about 1,024 tokens take about as long as with EXL3. Use this fork to try the FITQ2 weights or to work on the kernels.

Tokens per second on that machine, 27 to 29 December 2026:

| | EXL3 | FITQ2 |
|---|---:|---:|
| Prompt of about 128 tokens | 264 | 274 |
| Prompt of about 1,024 tokens | 766 | 778 |
| Prompt of about 4,096 tokens | 979 | 1,037 |
| Prompt of about 8,192 tokens | 914 | 1,115 |
| Document of 17,770 tokens, repeated until the GPUs are warm | 913 | 1,039 |
| Prompt of 32,768 filler words, repeated until the GPUs are warm | 1,141 | 1,185 |
| One chat | 62.6 | 68.3 |
| Two chats together | 82.1 | 95.6 |

The first four rows are medians of three prompts, measured with an earlier version. FITQ2 used `PREFILL_LANES=3`; EXL3 is shown with its better
setting of two or three chunks per row. Single runs differ by up to 40%, and EXL3 got slower from run to run, so these rows are only a rough comparison.
The two warm prompt rows are means of three runs with
this version. Both engines used `PREFILL_LANES=3` there; EXL3 ran with 786,432 positions instead of 1,048,576, because the third chunk does not fit safely
otherwise. With its default of two chunks EXL3 reached 852 and 1,113. The chat rows are means over 16 chats of 192
tokens, one at a time and in 8 pairs, two rounds each. EXL3 and FITQ2 ran one after the other, not alternating. EXL3 ran in the version before this one
with all 512 experts of the drafter and 851,968 positions, FITQ2 in this version with 786,432. This version computes one attention matrix of 16 blocks on the second R9700 during chats, for FITQ2 only. Each chat row shows EXL3 with its better setting: up to two drafts with one chat, one draft with two chats. Its other results were 60.9 with one chat and one draft, and
75.8 with two chats and two drafts. FITQ2 used up to two drafts in both rows.

Accuracy has only been compared with both the original model and EXL3 on one prompt. The mean KL divergence is 0.0074, against 0.0149 for EXL3, but the most likely
token agrees on 98.2% of positions, against 99.3% for EXL3. One prompt is too little to call either more accurate.

## FITQ2

It runs as a hybrid: 24 of the 36 expert layers and 413 other matrices come from the 3.5-bit FITQ2 files, the other 12 expert layers stay in 3.0-bit EXL3.
That is what fits into the memory of these three GPUs with 786,432 positions and all 512 experts of the drafter. **Both sets of model files are needed.**

The FITQ2 files are [Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw)
at revision `382e7a98a2a53b4e49c1c2e84782aa638bafaaef`, 183 GB. The EXL3 files are described [below](#model-files).

Build as described [below](#build), then set four variables before starting the server:

```bash
export K5_PLAN_JSON=$PWD/full/fitq2-plan.json
export K5_PREPARED_JSON=$PWD/full/fitq2-data.json
export K5_FITQ_CKPT=~/models/nemochonk-fitq2
export PREFILL_LANES=3
```

`PREFILL_LANES=3` works on three chunks of a prompt at once instead of two. The plan leaves room for the third on the first R9700.

The plan places the experts for chats and documents alike. Moving FITQ2 experts between the cards and Strix Halo left the output bit-identical in tests.
Moving EXL3 experts changes it slightly, because the F16 matrix instruction rounds differently on the two GPU types.

Each chat drafts a second token when the drafter is sure enough. Drafts are always checked: 16 greedy test chats gave the same text with one and
two drafts, alone and in pairs. Four settings control it:

| Variable | Default | Meaning |
|---|---:|---|
| `DRAFTS` | 2 | most tokens drafted per step while one chat generates; 1 turns the second draft off |
| `DRAFTS_SHARED` | 2 | the same for each of two chats that generate together |
| `DRAFT_SECOND_FROM` | 70 | least probability of the first draft, in percent, for drafting a second |
| `DRAFT_BOTH_FROM` | 40 | least probability of both drafts together, in percent, for using the second |

The drafter's large matrices are packed to 8 bits when the engine starts, and two chats draft together, so that these matrices and the output matrix are
read once for both. In 48 chats 8 bits changed the share of right first drafts from 71.1% to 70.8%.

All 512 experts of the drafter are loaded instead of 256. That needs memory on the first R9700, and so do the experts that made room on the second one for the 16 copied attention matrices (`keys_on_card1` in the plan). The context is therefore 786,432 positions instead of 1,048,576.
In 16 chats, right drafts rose from 1,505 of 2,222 to 1,584 of 2,203. For the longer context, build a manifest with `--draft-experts 256` and set
`NEMO_MAX_SEQ=1048576`.

Without `K5_PLAN_JSON` the engine uses only the EXL3 files, like the original.

| Path | Contents |
|---|---|
| `src/fitq2/` | loader, Hadamard rotation, matrix and expert kernels, placement and routing |
| `src/full_model.hip` | the engine with the FITQ2 path added |
| `src/mtp_shared.hip` | the 8-bit drafter that serves both chats at once |
| `full/fitq2-plan.json` | which layers stay in EXL3 and which GPU holds each expert |
| `full/fitq2-data.json` | sizes and offsets of the FITQ2 tensors for that plan |

`build/fitq2_prompt_bench` compares the matrix kernels with a slow reference on random weights and prints their times. The other FITQ2 tests need
extracts of the model files and are not included. There is no release archive of this fork.

[docs/bandwidth-map.html](docs/bandwidth-map.html) is a searchable report of the memory bandwidth each kernel uses while writing answers, and of where the GPUs wait.
Download it and open it in a browser. It was recorded with an earlier build than the current one.

The rest of this page describes the original engine.

## The original engine

Runs NemoChonk Flash 422B A24B (EXL3, 3.0 bits per weight) on two Radeon AI PRO R9700 and the GPU of a Ryzen AI MAX+ 395 (Strix Halo), with an
OpenAI-compatible API and 1,048,576 positions of context. The kernels are written in HIP for exactly these GPUs (`gfx1201` and `gfx1151`).

![NemoChonk Flash 422B on two R9700 and Strix Halo: R9700-0 holds trunk, caches and drafter, R9700-1 the router, Strix Halo 12,874 of the 18,432 experts](https://github.com/BeebroxAI/nemochonk-engine/raw/master/assets/nemochonk-422b-recipe.webp)

**The 3.0-bit quantization this engine runs was made by [Mia's AI Lab](https://huggingface.co/Mia-AiLab).** Thank you! [Credits](#credits) lists everyone whose work it builds on.

The engine and the API run in one process: Python answers HTTP and calls the engine in `libnemochonk.so`, which holds the model on all three GPUs.

It was built and measured on one machine. [CONFIGURATION.md](CONFIGURATION.md) describes that machine: drivers, firmware, power, PCIe and USB4.
The placement of the experts fills all three GPUs almost completely, so it does not fit other GPUs or less memory.

## Run the release

The archive is on [GitHub](https://github.com/BeebroxAI/nemochonk-engine/releases/tag/p45) and on [Hugging Face](https://huggingface.co/BeebroxAI/nemochonk-engine/tree/main/release).

Needs:

- the GPUs above: two R9700 with 32 GB each, and Strix Halo with 128 GB of RAM of which the GPU may use 108 GiB (`ttm.pages_limit`, see [CONFIGURATION.md](CONFIGURATION.md#kernel-options))
- the R9700s as HIP devices 0 and 1, Strix Halo as device 2
- Linux x86-64 with the `amdgpu` kernel driver, glibc 2.38 or newer and libstdc++ of GCC 13.2 or newer
- read and write access to `/dev/kfd` and `/dev/dri/renderD*`
- an unlimited `ulimit -l`: 2.8 GB of the model stay locked in RAM
- the model files, 164 GiB

ROCm and Python are in the archive and need no installation.

```bash
sha256sum -c nemochonk-engine-*.tar.zst.sha256
tar --zstd -xf nemochonk-engine-*-linux-x86_64.tar.zst
cd nemochonk-engine-*-linux-x86_64
sha256sum -c --quiet SHA256SUMS
export NEMO_MODEL_DIR=~/models/nemochonk-full
python/bin/python3.12 -I scripts/check_checkpoint.py --fetch
./nemochonk --host 127.0.0.1 --port 8735
```

`/health` reports `"model_loaded": true` when the model is ready.

```bash
curl http://127.0.0.1:8735/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "nemochonk-native", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 200}'
```

SIGTERM or Ctrl+C cancels the running requests, frees the GPUs and ends the process.

| Setting | Default | Meaning |
|---|---|---|
| `--host` | `0.0.0.0` | address to listen on. There is no login, so use `127.0.0.1` outside a trusted network |
| `--port` | `8731` | port |
| `NEMO_MODEL_DIR` | `~/models/nemochonk-full` | folder of the model files |
| `NEMO_MAX_SEQ` | `786432` | positions that the two chats share |

Only one program may use the GPUs at a time. The engine holds `/var/tmp/nemochonk-gpu.lock`; a second one waits for it.

### Model files

The model needs 39 files, all from Hugging Face. `scripts/checkpoint.sha256` lists their hashes and `scripts/check_checkpoint.py` compares them.

| Files | Source |
|---|---|
| 36 base shards, `model-mtp.safetensors`, `tokenizer.json` | [BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw](https://huggingface.co/BeebroxAI/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw), our copy of the quantization by [Mia-AiLab](https://huggingface.co/Mia-AiLab) |
| `head-mtp.safetensors` | [jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold](https://huggingface.co/jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold) |

`scripts/check_checkpoint.py --fetch` downloads all missing files, 176 GB in total.
The 3.0-bit quantization was made by Mia's AI Lab. Their page for it no longer opened on 24 December 2026, so we uploaded our copy, unchanged.
Other 3.0-bit versions, such as [raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw](https://huggingface.co/raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw), are split differently and do not work with this manifest.

The base model is [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) by Mistral AI, under the
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md). The EXL3 format is from [ExLlamaV3](https://github.com/turboderp-org/exllamav3) by turboderp.
No model files are part of this repository or its releases.

## API

`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/status`, `/health`, `/slots` and `/metrics`.

- Two requests run at a time, more wait. Text only.
- `reasoning_effort` is `none`, `low`, `high` (default) or `max`. Reasoning comes back as `reasoning_content`, tool calls as `tool_calls`.
- Decoding is greedy unless `temperature` is above 0. `top_p`, `min_p` and `seed` work; unsupported parameters such as `stop` return status 400.
- A follow-up request reuses the tokens it shares with earlier ones.
- Without `max_tokens`, an answer ends after 32,768 tokens.
- Beyond about 260,000 tokens the model starts to mix up facts.

[deploy/dashboard/README.md](https://github.com/BeebroxAI/nemochonk-engine/blob/master/deploy/dashboard/README.md) has the details.

## Speed

Measured on the machine in [CONFIGURATION.md](CONFIGURATION.md) at 1,048,576 positions with drafting on:

| | |
|---|---:|
| Loading the model | 80 s |
| One chat, mean of 69 answers | 17.1 ms per token |
| One chat, tokens per second | 55 |
| Two chats together, tokens per second | 71 |
| Prompt of 8,192 tokens, after a minute of rest | 7.0 to 7.2 s |
| Prompt of 8,192 tokens, after several others without a pause | 8.0 to 8.5 s |
| Prompt of 1,048,400 tokens (older build) | 1,585 s, then 35 ms per token |

[OPTIMIZATION.md](https://github.com/BeebroxAI/nemochonk-engine/blob/master/OPTIMIZATION.md) records how each figure was measured, what made the engine faster and what did not.

![Measured results: 55.1 tokens per second with one chat, 71.1 with two, 8,192 prompt tokens in 7.0 to 7.2 s, HumanEval 163 of 164, recall by context length](https://github.com/BeebroxAI/nemochonk-engine/raw/master/assets/nemochonk-422b-results.webp)

## HumanEval

163 of 164 tasks passed (99.4%) in one run on 24 December 2026 with build P42: first sample per task, no retries.

- HumanEvalSweep from `ciru-ai/benchmarks` at `3968572`, preset `mistral-5-flash`: temperature 1.0, `min_p` 0.005, `reasoning_effort` `low`, at most 8,192 output tokens
- 56,105 output tokens in 937.8 s, thinking included, two requests at a time
- HumanEval/145 failed: the model was still reasoning at the token limit and gave no answer

[results/humaneval-p42.json](https://github.com/BeebroxAI/nemochonk-engine/blob/master/results/humaneval-p42.json) has every request, answer and verdict.
The run was not repeated on P45, which gave the same logits and answers as P42 in the comparison of both builds.

## Example: a pagoda from one prompt

The model wrote and tested this three.js scene in a coding agent, on build P42: 76 turns, 79 tool calls, 101,275 output tokens, 51 minutes.
The result is one HTML file of 1,184 lines, [examples/pagoda.html](https://github.com/BeebroxAI/nemochonk-engine/blob/master/examples/pagoda.html); it loads three.js from the internet. The picture shows its unedited first frame with lettering and logos on top.

![The pagoda scene "Last Light": a white four-tier pagoda in front of the moon, with cherry trees, a red gate and a bridge over a pond](https://github.com/BeebroxAI/nemochonk-engine/raw/master/assets/nemochonk-422b-pagoda.webp)

## Build

The build uses its own ROCm SDK in `toolchain/`, which is not in git: TheRock commit `b324869fb3116353ac7eec5e6926aa3d452ac987` (ROCm 10.1.0, HIP 7.16.26385,
clang 24.0.0git `d6f6cb69`) in `toolchain/rocm-python/`, and the Fedora libstdc++ 16 and glibc in `toolchain/sysroot/`.

```bash
python3 scripts/build_native.py libnemochonk.so full_model
python3 scripts/package_runtime.py VERSION PYTHON_FOLDER SITE_PACKAGES OUTPUT_FOLDER
```

`full_model` is the same engine as a program of its own, for tests and measurements. `scripts/quality_gate.py` checks it against reference logits and a recall test.

## Credits

- [Mia's AI Lab](https://huggingface.co/Mia-AiLab) ([@MiaAI_lab](https://x.com/MiaAI_lab)): the 3.0-bit EXL3 quantization, the 36 base shards and the MTP block that this engine runs
- [turboderp](https://github.com/turboderp-org/exllamav3): the EXL3 format and ExLlamaV3
- [Morrowmake](https://github.com/Morrowmake/fitq): the FITQ format
- [Niels Lohmann](https://github.com/nlohmann/json): JSON for Modern C++
- [jayleaton](https://huggingface.co/jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold): the drafter head
- [mrfakename](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-HF): the chat template
- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview): the base model

## Licence

The engine is under the [Apache License 2.0](LICENSE). [NOTICE](NOTICE) lists the parts that are not: the chat template, which is under Mistral's licence, the JSON library and the HumanEval tasks.
The release also contains Python, ROCm and other libraries; their licences and sources are in `licenses/` of the archive (`deploy/licenses/` here).
