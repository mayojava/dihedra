# Dihedra

Dihedra is a local web app for exploring open-weight language models. Inspect real tensor values, query model parameters, run Qwen on your own hardware, and explore attention by token, layer, and head.

It reads **GGUF** and **Safetensors** checkpoints. Inference supports dense **Qwen2, Qwen2.5, and Qwen3**, with Apple Silicon Metal acceleration for GGUF models.

## Features

| Workspace | What you can do |
| --- | --- |
| **Explore** | Browse layers and tensors, view weight heatmaps and numeric values, inspect individual weights and quantization bytes, and slice higher-rank tensors. |
| **Query** | Filter tensors by name, component, layer, and size. Scan for statistics and large absolute values, then jump to their coordinates. |
| **Playground** | Stream local generation, adjust sampling settings, inspect generated tokens and candidate probabilities, cancel runs, and reopen saved results. |
| **Attention** | Explore actual attention probabilities by query token, layer, and head. Inspect prefill/decode steps and download captured arrays. |
| **Compare** | Compare matching checkpoint tensors with shared color scales, difference heatmaps, and numerical delta statistics. |

Runs retain their settings, events, execution metadata, and captured attention. Export run records as JSON and attention arrays as a separate ZIP.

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

Click **Open model** and choose a local path, upload files/a folder, or download a reference **Qwen2.5-0.5B-Instruct** checkpoint as Safetensors or GGUF Q4_K_M.

| Input | Available functionality |
| --- | --- |
| A supported Qwen `.gguf` file | Weight inspection and quantized inference. Configuration and tokenizer are embedded in the file. |
| A complete floating-point Qwen folder | Weight inspection and Transformers inference. |
| A standalone `.safetensors` file | Weight inspection. Open the complete model folder to enable inference. |

A Safetensors inference folder needs `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `model.safetensors`, or its shard index and all referenced shards. Quantized Safetensors runtime loading is not supported.

Opening a local path reads the original files without copying them. Uploading files copies them into app storage. If a folder contains multiple GGUF files, select the particular file you want to open.

To capture attention:

1. Open a supported model and switch to **Playground**.
2. Select a device, enter a short prompt, and enable **Capture attention**. Keep the prompt, chat-template tokens, and requested output within **128 tokens**.
3. Generate, then switch to **Attention**.
4. Choose a query token, layer, and head. Select a matrix cell or key token to inspect its probability.
5. Reopen the saved run later or use **Download attention arrays** to export it.

The maps come from the same forward pass that generates the output. GGUF capture reads llama.cpp's post-softmax attention tensors and keeps Metal offload enabled; Safetensors capture uses Transformers' eager attention implementation. Heads are captured individually without averaging. Attention probabilities describe token routing; causal explanations require additional analysis.

## Architecture

```mermaid
flowchart LR
    Browser["Browser: React, TypeScript, Canvas"]
    API["Python: FastAPI"]
    Worker["Inference worker: Transformers or llama.cpp"]
    Database[("SQLite: catalog, runs, events")]
    Files[("Local files: weights, attention arrays")]

    Browser <-->|REST and SSE| API
    API <-->|Process queues| Worker
    API <--> Database
    API --> Files
    Worker --> Files
```

- **Frontend:** React manages the workspaces and selections; Canvas renders tensor and attention visualizations. Vite builds the frontend into `dihedra/static/`, which FastAPI serves alongside the API.
- **Backend:** FastAPI handles imports, bounded tensor reads, queries, comparisons, run history, and exports. Server-Sent Events stream generation updates to the browser.
- **Inference:** A separate Python process loads models and runs generation. Safetensors uses PyTorch and Transformers; GGUF uses `llama-cpp-python` and a native GGML attention callback.
- **Storage:** SQLite persists model/tensor metadata, runs, and sequenced events. Weight files stay on disk; attention captures are stored as compressed NumPy arrays with JSON manifests.

The main code lives in `frontend/src/`, `dihedra/app.py`, `dihedra/catalog.py`, `dihedra/inference.py`, `dihedra/native_gguf.py`, and `dihedra/attention.py`. Backend tests are in `tests/`; browser tests are in `frontend/tests/`.

## Hardware and current limits

| Model format | Inference devices |
| --- | --- |
| GGUF | CPU; Apple Metal on supported Apple Silicon Macs. **Automatic** prefers Metal and falls back to CPU with a reported reason. |
| Safetensors | CPU, Apple MPS, or CUDA through PyTorch, subject to runtime/hardware availability. |

Explicit **Apple Metal** selection reports an error if Metal is unavailable. Actual device information is shown in the UI and saved with the run. Safetensors execution uses float32 on CPU/MPS and float16 on CUDA.

- One inference run executes at a time.
- Generation is capped at **4,096 total context tokens** and **256 new tokens**, subject to the model's own context limit.
- Attention capture is limited to **128 total tokens** and **64 MiB** of retained arrays. It adds overhead and disables flash attention. The final sampled token has an attention query only if a subsequent forward pass evaluates it.
- Tensor scans are capped at **20 million elements**; larger tensors remain accessible through bounded tiles.
- Quantized GGUF values are decoded stored weights. Stored element counts may differ from nominal parameter counts, particularly when an output head is stored separately.
- Checkpoint comparison requires matching tensor names, shapes, and axes. Automatic alignment across formats is not implemented.
- Split GGUF files and big-endian GGUF are not supported. The GGUF adapter requires the pinned `llama-cpp-python==0.3.38` ABI.

## Configuration and local data

| Variable | Default | Purpose |
| --- | --- | --- |
| `DIHEDRA_PORT` | `7777` | Server port. |
| `DIHEDRA_DATA_DIR` | `.dihedra/` in the project root | Model downloads, imports, catalog, and saved runs. |
| `DIHEDRA_PYTHON` | Detected Python 3.12/3.13 | Python executable used to create the virtual environment. |
| `DIHEDRA_MAX_INFERENCE_PARAMETERS` | `2000000000` | Safetensors inference size limit. |
| `DIHEDRA_MAX_GGUF_PARAMETERS` | `16000000000` | GGUF inference size limit, measured in stored elements. |

These inference size limits are configurable guards; actual capacity depends on available memory. Legacy `LATTICE_*` configuration names remain accepted, with `DIHEDRA_*` taking precedence.

Stop a running instance before changing its port or data directory. For example:

```bash
./start.sh --port 7780 --data-dir /path/to/dihedra-data
```

By default, `.dihedra/` contains `catalog.sqlite`, `models/`, `imports/`, and `runs/`. Lifecycle state and `server.log` remain in the project's `.dihedra/` even when you configure a different data directory. Environments, dependencies, models, and saved runs are excluded from Git.

Inference runs locally. Initial dependency installation and optional reference-model downloads require internet access. The server binds to loopback and uses local sessions and Host/Origin checks. It is designed for local use; shared hosting requires an authentication and storage design.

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

Trained-model tests look for reference checkpoints in `.dihedra/models/`; override their paths with `DIHEDRA_E2E_GGUF` and `DIHEDRA_E2E_HF`. These checks are skipped when the corresponding weights are absent. The GGUF browser inference test requires a Metal-capable Apple Silicon Mac. Tests cover real file values, imports, queries, generation, attention capture, saved runs, comparison, and responsive layouts.

## Troubleshooting

- **Python not found:** install Python 3.12/3.13 or run `DIHEDRA_PYTHON=/path/to/python ./setup.sh`.
- **Port occupied:** stop the process using that port or choose another with `./start.sh --port 7780`.
- **Native dependency build fails:** install the platform's C/C++ toolchain and rerun `./setup.sh`.
- **Metal unavailable:** check for native arm64 Python and a Metal-enabled `llama-cpp-python` build. After rebuilding the package below, restart the app:

  ```bash
  CMAKE_ARGS="-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_CCACHE=OFF" \
    .venv/bin/python -m pip install --force-reinstall --no-cache-dir --no-binary=llama-cpp-python llama-cpp-python==0.3.38
  ```

Bundled frontend dependencies and icons retain their respective licenses; see [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt).
