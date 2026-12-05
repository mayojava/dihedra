# Dihedra

Dihedra is a local web app for exploring open-weight language models. Inspect real tensor values, query model parameters, run compatible text models on your own hardware, watch a prediction form block by block, and explore attention by token, layer, and head.

It reads **GGUF** and **Safetensors** checkpoints. Generation uses the installed **Transformers** and **llama.cpp** runtimes instead of a model-family allowlist. GGUF inference supports Apple Silicon Metal acceleration. Models still need a runtime-compatible architecture, tokenizer, and enough memory.

## Features

| Workspace | What you can do |
| --- | --- |
| **Model browser** | Search every kind of model on Hugging Face, see the machine each checkpoint needs and whether it fits yours, then download a GGUF quantization or complete Safetensors checkpoint and open it directly. |
| **Model Profile** | See architecture, dense/MoE structure, reasoning declarations or template controls, and the evidence behind each label. |
| **Explore** | Browse layers and tensors, view weight heatmaps and numeric values, inspect individual weights and quantization bytes, and slice higher-rank tensors. Round any tensor to fewer bits in the quantization lab, and make a smaller GGUF of a whole model. |
| **Query** | Filter tensors by name, component, layer, and size. Scan for statistics and large absolute values, then jump to their coordinates. |
| **Playground** | Stream local generation, adjust sampling settings, inspect generated tokens and candidate probabilities, cancel runs, and reopen saved results. |
| **Lens** | Read every block's best guess for each output token (the logit lens), see where the produced token takes the lead, and jump to that block's attention or weights. |
| **Quantized** | Read one response with the model and with a copy whose weights are rounded, and see how far the predictions and each block's output moved. |
| **Attention** | Explore actual attention probabilities by query token, layer, and head. Inspect prefill/decode steps and download captured arrays. |
| **Compare** | Compare matching checkpoint tensors with shared color scales, difference heatmaps, and numerical delta statistics. |

Runs retain their settings, events, execution metadata, block readings, and captured attention. Export run records as JSON and attention arrays as a separate ZIP.

## Run locally

### Requirements

- **Git** and **Python 3.12 or 3.13**.
- A Unix-like environment with **Bash** for the start/stop scripts.
- Enough RAM for your chosen model. On Apple Silicon, use native **arm64 Python** for Metal acceleration.
- A C/C++ toolchain if `llama-cpp-python` needs to compile. On macOS, install Xcode Command Line Tools with `xcode-select --install`.

Node.js is needed only for frontend development. Compiled frontend assets are included in the repository.

### Clone and start

```bash
git clone https://github.com/mayojava/dihedra.git
cd dihedra
./start.sh
```

Open **[http://127.0.0.1:7777](http://127.0.0.1:7777)**.

On first launch, the script creates `.venv/` and installs the Python dependencies. The server runs in the background, so you can close the terminal. No virtual environment activation is required. Model weights are loaded or downloaded separately.

| Command | Purpose |
| --- | --- |
| `./start.sh` | Start the server; reuse the running instance if already started. |
| `./stop.sh` | Stop the server and inference worker, preserving models and saved runs. |
| `./status.sh` | Show server status, URL, data directory, and log location. |
| `./setup.sh` | Install Python dependencies without starting the server. |
| `tail -f .dihedra/server.log` | Follow the server log. |

On macOS, you can also double-click `Run Dihedra.command` or `Stop Dihedra.command`.

## Load a model and use the app

Click **Browse models** to search Hugging Face, or **Open model** to use existing files on your computer.

1. In **Browse models**, search by model name or an exact `owner/model` ID. Every kind of model is listed; narrow by format or task, and sort by download count or recent updates.
2. Select a result and choose a checkpoint/quantization. The browser shows its download size, the memory it needs, whether it fits this machine, license (when supplied), and what the installed runtimes can do with it. A GGUF checkpoint split into parts is one choice, downloaded together. llama.cpp checks a GGUF file when it first loads it.
3. Click **Download & open**. Follow byte/file progress and cancel if needed. A dropped or stalled connection resumes by itself; if the connection stays down the download stops, and you can resume the partial file later, including after a server restart. Completed downloads appear in your local library; **Open model** in the download shelf reopens them.
4. Use **Explore**, **Query**, or **Playground** with the downloaded model. A download continues if you close the dialog. Dihedra keeps an active inference run selected until you stop it.

The machine badge is worked out on the computer Dihedra is running on, from its memory, its Apple or NVIDIA GPU, and the free space in the data directory. Memory figures are estimates: the size of the weights plus 15% and 0.5 GiB. Safetensors checkpoints that Dihedra can run are sized as 32-bit floats, or 16-bit on an NVIDIA GPU, because that is how it loads them; GGUF files, and weights Transformers has no loader for, are sized as stored. Search results are sized from the Hub's parameter counts, and GGUF repositories as a typical 4-bit file, until you select a checkpoint. A checkpoint **fits** when it needs up to 70% of the machine's memory and is a **tight** fit up to 90%. The machine is the only thing that limits a download. Any GGUF or Safetensors file in a repository can be downloaded and its tensors explored, whatever kind of model it belongs to. Where the installed runtime cannot generate text with a checkpoint, the browser says why in a note beside the badge instead of refusing it: for example, an architecture newer than the pinned Transformers, or weights with no model configuration. Vision projectors, importance matrices, and other GGUF files that are not language models on their own are listed separately. The one thing that stops a download is a checkpoint whose files cannot be identified, such as a shard index pointing at files the repository does not have.

Downloads are pinned to the inspected Hub commit and verified against Hub file checksums before indexing. A GGUF download fetches one checkpoint, with every part of a split one; Safetensors downloads include the checkpoint's shard index/weights, configuration, and tokenizer assets, or a single weights file when that is what you chose. Repository Python code and pickle weights are not downloaded or executed. One browser download runs at a time.

For gated/private models, first obtain access and accept any terms on the Hugging Face model page. Authenticate on the computer running Dihedra with `.venv/bin/hf auth login`, or restart the server with `HF_TOKEN` in its environment. Credentials stay on the backend; the browser has no token field. Resume after access is granted. Public models normally need no login.

The local-file dialog also retains the optional **Qwen2.5-0.5B-Instruct** starter downloads as Safetensors or GGUF Q4_K_M.

| Input | Available functionality |
| --- | --- |
| A runtime-compatible `.gguf` file | Weight inspection and quantized inference. Configuration and tokenizer are embedded in the file. |
| A complete floating-point Transformers causal language model folder | Weight inspection and Transformers inference. |
| A standalone `.safetensors` file | Weight inspection. Open the complete model folder to enable inference. |

A Safetensors inference folder needs `config.json`, local tokenizer assets (for example `tokenizer.json` or SentencePiece files), and `model.safetensors`, or its shard index and all referenced shards. The architecture must have a built-in `AutoModelForCausalLM` implementation in the installed Transformers version. Custom Python model code is not executed. Quantized Safetensors runtime loading is not supported.

Opening a local path reads the original files without copying them. Uploading files copies them into app storage. If a folder contains multiple GGUF files, select the particular file you want to open.

Generation, attention capture, activation capture, and the logit lens are separate capabilities. The model loader detects them and disables unavailable capture controls without blocking generation. Models without chat templates use raw prompts. The bundled Qwen download is an optional starter checkpoint.

The **Model Profile** panel appears for loaded models and selected Hub checkpoints. Expand **View evidence** under any label to inspect the exact metadata field and its source. Badges distinguish **Checkpoint metadata**, **Publisher-declared**, **Inferred**, **Unknown**, and conflicting declarations. MoE profiles include expert counts and experts selected per token when declared. Missing expert fields alone do not establish that a model is dense.

Reasoning labels use explicit metadata declarations and statically parsed chat-template controls. Model names and `<think>` delimiters alone do not establish reasoning support; absence of evidence remains **Unknown**. A detected `enable_thinking` conditional indicates a template formatting control, not a benchmark of reasoning quality or a verified runtime toggle. This feature does not add thinking controls or expert-routing capture.

GGUF previews use available repository declarations until the file is downloaded; loaded GGUF profiles read selected embedded header fields. Hub source metadata and the inspected revision are retained with new downloads for offline attribution. Older library entries gain profiles from their local metadata without a catalog migration. Classification and actual runtime/capture availability remain separate.

To capture attention:

1. Open a model and switch to **Playground**.
2. Select a device, enter a short prompt, and enable **Capture attention**. Set **Attention token limit** and **Attention memory (MiB)** for the run. The token budget includes the prompt, chat template, and requested output.
3. Generate, then switch to **Attention**.
4. Choose a query token, layer, and head. Select a matrix cell or key token to inspect its probability.
5. Reopen the saved run later or use **Download attention arrays** to export it.

The maps come from the same forward pass that generates the output. GGUF capture reads llama.cpp's post-softmax attention tensors and keeps Metal offload enabled; Safetensors capture uses Transformers' eager attention implementation. Heads are captured individually without averaging. Attention probabilities describe token routing; causal explanations require additional analysis.

To watch a prediction form on a Safetensors model:

1. In **Playground**, leave **Capture logit lens** on and generate.
2. Switch to **Lens**. Rows are transformer blocks, columns are output tokens, and each cell shows the token that block would predict. Color shows how much probability the block gives the token that was actually produced.
3. Select a cell to see that block's top guesses and where the produced token ranked, then follow it to **Attention** or to the block's weights.

This is the logit lens: the model's own final normalization and output head are applied to each block's output at the position that predicts the next token. Only the last block's reading is something the model was trained to produce, so every forward pass checks that it reproduces the model's real logits, and the run stops with an explanation if it does not. Earlier rows show what the output layer can already read at that depth. They are a reading aid, not a causal account of how the answer was computed.

### Quantization

Quantizing stores each weight in fewer bits: a group of weights shares a scale, and each weight becomes a small whole number of steps of it. Dihedra shows this at three levels.

1. **One tensor.** In **Explore**, the quantization lab rounds the selected tensor to a format such as `Q4_0` in memory. It shows the bits per weight, the size before and after, the error, one block of weights before and after on the grid of allowed values, and how far weights moved across the whole tensor. The rounding is done by the gguf library's reference code, so the numbers are what a GGUF file would hold. Nothing is written.
2. **A whole model.** Below the lab, **Quantize the whole model** makes a smaller GGUF of the open GGUF model with the bundled llama.cpp (`Q8_0` down to `Q2_K`, including `Q4_K_M`). Each choice shows its expected size and whether the result fits this machine. The work runs in its own process, can be stopped, leaves the original untouched, and adds the result to the library. Starting from a 16- or 32-bit file gives the best result; starting from a file that is already quantized is allowed and says what it costs. Safetensors models have to be converted to GGUF elsewhere first.
3. **Behaviour.** In **Playground**, set **Compare with a quantized copy** to a format and generate with a Safetensors model. After the response, Dihedra reads the same tokens again with the original weights and with the weights rounded in memory, and **Quantized** shows the result: how often both predict the same token, how far the probabilities moved, how far each block's output moved, and, where the logit lens applies, each block's best guess in both. The next run loads the model again, because the rounded weights are discarded.

## Architecture

```mermaid
flowchart LR
    Browser["Browser: React, TypeScript, Canvas"]
    API["Python: FastAPI"]
    Hub["Hugging Face Hub"]
    Downloads["Download manager: pinned revisions, checksums"]
    Worker["Inference worker: Transformers or llama.cpp"]
    Database[("SQLite: catalog, runs, events")]
    Files[("Local files: weights, attention arrays")]

    Browser <-->|REST and SSE| API
    API <-->|Process queues| Worker
    API <--> Database
    API --> Files
    API --> Downloads
    Downloads <--> Hub
    Downloads --> Files
    Downloads --> Database
    Worker --> Files
```

- **Frontend:** React manages the workspaces and selections; Canvas renders tensor and attention visualizations. Vite builds the frontend into `dihedra/static/`, which FastAPI serves alongside the API.
- **Backend:** FastAPI handles imports, bounded tensor reads, queries, comparisons, run history, and exports. Server-Sent Events stream generation updates to the browser.
- **Inference:** A separate Python process loads models and runs generation. Safetensors uses PyTorch and Transformers; GGUF uses `llama-cpp-python` and a native GGML attention callback.
- **Model discovery:** `dihedra/hub.py` uses the Hugging Face Hub API for search and file metadata. A background download manager saves resumable jobs, streams files into local storage, verifies them, then registers them with the existing catalog. Generation still runs locally and can continue during a download.
- **Storage:** SQLite persists model/tensor metadata, runs, and sequenced events. Weight files stay on disk; attention captures are stored as compressed NumPy arrays with JSON manifests.

The main code lives in `frontend/src/`, `dihedra/app.py` (app factory and local-session guard), `dihedra/routes/` (HTTP endpoints, grouped by resource), `dihedra/catalog.py`, `dihedra/inference.py` (worker process and run manager), `dihedra/transformers_model.py` and `dihedra/native_gguf.py` (the two generation backends), `dihedra/attention.py`, `dihedra/lens.py` (per-block predictions), `dihedra/hardware.py` (machine detection and checkpoint requirements), and `dihedra/models.py` (architecture metadata and capture capabilities). Backend tests are in `tests/`; browser tests are in `frontend/tests/`.

## Hardware and current limits

| Model format | Inference devices |
| --- | --- |
| GGUF | CPU; Apple Metal on supported Apple Silicon Macs. **Automatic** prefers Metal and falls back to CPU with a reported reason. |
| Safetensors | CPU, Apple MPS, or CUDA through PyTorch, subject to runtime/hardware availability. |

Explicit **Apple Metal** selection reports an error if Metal is unavailable. Actual device information is shown in the UI and saved with the run. Safetensors execution uses float32 on CPU/MPS and float16 on CUDA.

- What Dihedra can generate with is set by its two pinned runtimes, not by rules of its own: Transformers 5.26.0 for Safetensors and the llama.cpp bundled with `llama-cpp-python==0.3.38` for GGUF. An architecture newer than those opens for exploring its weights and reports the runtime's reason when asked to generate. Repository Python code is never executed, so models that need custom code do not generate either.
- Capture is on by default for the architectures it is tested on: Qwen2/Qwen3 and Llama for GGUF attention, and seventeen Transformers families including Llama, GPT-2, Gemma, Mistral, and Phi for Safetensors attention, block activations, and the logit lens. Any other Safetensors text model Transformers loads can opt in from the Playground. Every capture is checked at run time, so an architecture it does not fit stops the run with an explanation instead of saving wrong values.
- Architectures that mix attention with other kinds of block, such as Qwen 3.5 and Qwen 4, have attention maps only for the blocks that attend; the Attention workspace lists those blocks by their real position.
- The logit lens and block activations read Safetensors models. GGUF block outputs are not captured yet, and GGUF attention capture is limited to the tested architectures. Each token takes one extra pass through the output layer per block, which is most noticeable on small models with large vocabularies; turn **Capture logit lens** off for faster generation.
- Current inputs and generation are text-only; vision, audio, diffusion, and embedding workflows need their own task adapters. A checkpoint that also takes images generates from text when Transformers has a text-generation class for it; its vision weights stay explorable and are not loaded for the run.
- One inference run executes at a time.
- Set **Context window** and **Max new tokens** per run in the Playground. Their defaults are **4,096** and **64** respectively; both are configurable. Prompt and output must fit within the requested window and the model's declared context limit.
- There is no parameter-count or model-upload size cap. Model loading is limited by the runtime, available memory, and disk space. Larger context windows also increase memory use.
- Attention capture defaults to **128 total tokens** and **64 MiB** of uncompressed retained arrays. Both budgets are configurable per run and through environment defaults. It adds overhead and disables flash attention. The final sampled token has an attention query only if a subsequent forward pass evaluates it.
- Tensor scans are capped at **20 million elements**; larger tensors remain accessible through bounded tiles.
- Quantized GGUF values are decoded stored weights. Stored element counts may differ from nominal parameter counts, particularly when an output head is stored separately.
- Checkpoint comparison requires matching tensor names, shapes, and axes. Automatic alignment across formats is not implemented.
- Big-endian GGUF is not supported. The GGUF adapter requires the pinned `llama-cpp-python==0.3.38` ABI, and runs on CPU or Apple Metal; it does not use NVIDIA GPUs yet. A split GGUF checkpoint opens from any of its parts when all of them sit in the same folder.

## Configuration and local data

| Variable | Default | Purpose |
| --- | --- | --- |
| `DIHEDRA_PORT` | `7777` | Server port. |
| `DIHEDRA_DATA_DIR` | `.dihedra/` in the project root | Model downloads, imports, catalog, and saved runs. |
| `DIHEDRA_PYTHON` | Detected Python 3.12/3.13 | Python executable used to create the virtual environment. |
| `DIHEDRA_CONTEXT_LENGTH` | `4096` | Default total context window, overridable per run. |
| `DIHEDRA_MAX_NEW_TOKENS` | `64` | Default maximum new tokens, overridable per run. |
| `DIHEDRA_ATTENTION_CONTEXT_LENGTH` | `128` | Default prompt + output token budget for attention capture. |
| `DIHEDRA_ATTENTION_MEMORY_MIB` | `64` | Default budget for uncompressed retained attention arrays, in MiB. |

The token settings are defaults, not application ceilings. The old `DIHEDRA_MAX_INFERENCE_PARAMETERS` and `DIHEDRA_MAX_GGUF_PARAMETERS` settings are no longer used. Legacy `LATTICE_*` names for active settings remain accepted, with `DIHEDRA_*` taking precedence.

Stop a running instance before changing its port or data directory. For example:

```bash
./start.sh --port 7780 --data-dir /path/to/dihedra-data
```

To change token defaults, restart the server with the desired settings:

```bash
./stop.sh
DIHEDRA_CONTEXT_LENGTH=32768 DIHEDRA_MAX_NEW_TOKENS=4096 ./start.sh
```

You can override both values in the Playground without restarting. The UI shows the effective token budget after applying the model's declared context limit. For longer captures, raise **Attention token limit** and **Attention memory (MiB)**, or disable capture for ordinary generation. Run exports record requested and effective context lengths plus capture budgets. For GGUF, changing context or capture budgets reloads the native context and callback.

For example, to start with a 1,024-token capture budget and a 2 GiB capture-array budget:

```bash
./stop.sh
DIHEDRA_ATTENTION_CONTEXT_LENGTH=1024 DIHEDRA_ATTENTION_MEMORY_MIB=2048 ./start.sh
```

The general **Context window** and the model's declared context limit still apply. Capture arrays grow roughly quadratically: an upper-bound estimate for ordinary cached decoding is `layers × query_heads × total_tokens² × 4` bytes. Dihedra checks the estimate before the forward pass and enforces cumulative uncompressed array bytes while saving frames. GGUF capture also bounds raw native tensors and derives prefill batching from the configured budget.

The capture-array budget does not include model weights, KV cache, computation buffers, or temporary copies; those need additional RAM/GPU memory. Compressed ZIP size can be much smaller than the uncompressed arrays counted against the budget. Run JSON and attention ZIP manifests retain the configured budgets; saved runs restore their capture settings. The API accepts `attention_context_length` in tokens and `attention_max_bytes` in bytes.

By default, `.dihedra/` contains `catalog.sqlite`, `models/`, `imports/`, and `runs/`. Browser downloads live in `models/hub/<repository-and-revision-hash>/`; the completed download shelf shows the exact path. `downloads/` stores durable job records and `hf-cache/` holds inspected configuration/index metadata. Partial weight files have an `.incomplete` suffix beside their destination files. These locations follow `DIHEDRA_DATA_DIR`. Lifecycle state and `server.log` remain in the project's `.dihedra/` even when you configure a different data directory. Environments, dependencies, models, and saved runs are excluded from Git.

Inference runs locally. Dependency installation, Hub search, and model downloads require internet access. Previously downloaded models work offline. The server binds to loopback and uses local sessions and Host/Origin checks. It is designed for local use; shared hosting requires an authentication and storage design.

If you change a model's source files, reopen it so the catalog can refresh its metadata. When moving the project, stop the server, keep its data directory, recreate `.venv/` at the new location, and run setup. Then update catalog paths from the new project root:

```bash
.venv/bin/python -m dihedra.relocate --old-root /previous/project/location
```

The relocation utility verifies the files and backs up the catalog before updating paths; model/tensor IDs and historical runs are preserved.

## Development

All commands below run from the repository root. Frontend development requires **Node.js 22.12 or newer** and npm.

To rebuild the included frontend assets:

```bash
./build-frontend.sh
```

This installs dependencies with `npm ci`, checks TypeScript, and builds into `dihedra/static/`. Commit both frontend source changes and the resulting compiled assets.

For hot reload, keep the Python server running with `./start.sh`, then run in a second terminal:

```bash
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open **[http://127.0.0.1:5173/static/](http://127.0.0.1:5173/static/)**. Vite proxies API requests to the Python server on port 7777.

For backend debugging, stop the background server with `./stop.sh`, then run `.venv/bin/python -m dihedra` in the foreground. Stop it with Ctrl+C.

### Tests

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

On an Apple Silicon Mac with Metal access, enable GPU integration checks:

```bash
DIHEDRA_TEST_METAL=1 .venv/bin/python -m pytest -q
```

For browser tests:

```bash
npm --prefix frontend ci
npm --prefix frontend run build
npm --prefix frontend exec -- playwright install chromium
npm --prefix frontend test
```

Browser tests start an isolated server on port **7782** and use `frontend/.test-data/`. They use Google Chrome on macOS if installed, otherwise Playwright's Chromium. Set `DIHEDRA_TEST_BROWSER` to use another Chromium executable.

GitHub Actions runs the linter, the backend tests on Linux CPU, and the frontend build on every push to `main` and every pull request. It also fails when `dihedra/static/` does not match a fresh build of `frontend/`. Metal, browser, and trained-model tests still run only locally.

Trained-model tests look for reference checkpoints in `.dihedra/models/`; override their paths with `DIHEDRA_E2E_GGUF` and `DIHEDRA_E2E_HF`. These checks are skipped when the corresponding weights are absent. The GGUF browser inference test requires a Metal-capable Apple Silicon Mac. Tests cover real file values, imports, queries, generation, attention capture, the logit lens, saved runs, comparison, and responsive layouts.

### Compatibility sweep

To check real checkpoints on your own hardware:

```bash
.venv/bin/python -m dihedra.sweep --plan   # list the variants and download sizes
.venv/bin/python -m dihedra.sweep          # download and check each model
```

For each model in its list, the sweep picks a variant the way the Hub browser does, downloads it, decodes a block of every stored tensor type, generates text, captures attention where an adapter exists, and checks the logit lens against the model's own output on Safetensors models. It prints a Markdown table and saves it with the full results in `.dihedra/sweep/`.

- Checkpoints over `--max-size-gb` (default 2) are skipped; raise it to include the larger entries.
- `--only qwen` filters by repository name and `--format gguf` by format, `--device cpu` forces CPU, and `--models my.json` uses your own list. `--list` prints the built-in list as a starting point.
- A model that passes is removed as soon as it has been checked. One that fails is kept, so a fix can be re-tested without downloading it again; `--keep-models` keeps everything.
- The sweep has its own data directory, so it does not touch your library or saved runs. Delete `.dihedra/sweep/` to remove whatever it kept.
- Gated models need the same Hugging Face login as the app.

## Troubleshooting

- **Python not found:** install Python 3.12/3.13 or run `DIHEDRA_PYTHON=/path/to/python ./setup.sh`.
- **Port occupied:** stop the process using that port or choose another with `./start.sh --port 7780`.
- **Native dependency build fails:** install the platform's C/C++ toolchain and rerun `./setup.sh`.
- **Metal unavailable:** check for native arm64 Python and a Metal-enabled `llama-cpp-python` build. After rebuilding the package below, restart the app:

  ```bash
  CMAKE_ARGS="-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_CCACHE=OFF" \
    .venv/bin/python -m pip install --force-reinstall --no-cache-dir --no-binary=llama-cpp-python llama-cpp-python==0.3.38
  ```

## License

Dihedra is released under the [MIT License](LICENSE).

Bundled frontend dependencies and icons retain their respective licenses; see [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt).
