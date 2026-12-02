# Dihedra

A local web app for exploring real open-weight model files, running Qwen, and inspecting actual attention by token, layer, and query head. The frontend uses React, TypeScript and Vite. FastAPI serves its compiled assets and API; a separate Python process handles inference. Prebuilt frontend assets are included, so running Dihedra requires no Node server or frontend build.

## Start

The standalone project on this Mac is installed at **`~/src/dihedra`**. It has a private Python runtime in `.python/` and its own virtual environment in `.venv/`. Its models, uploads, catalog and saved runs live in `.dihedra/`. It does not depend on the chat workspace.

```bash
cd ~/src/dihedra
./start.sh
```

Open **http://127.0.0.1:7777**. Start runs the server in the background and returns to your prompt; you can close Terminal. On macOS, double-click **Run Dihedra.command** to start or **Stop Dihedra.command** to stop.

| Command | What it does |
| --- | --- |
| `./start.sh` | Start the background server; starting twice keeps the existing instance. |
| `./status.sh` | Show the URL, PID, data directory and log location. Exits with status 1 when stopped. |
| `./stop.sh` | Stop this project's server and its inference worker, preserving models and saved runs. |
| `tail -f .dihedra/server.log` | Follow the log. Ctrl+C stops following the log. |
| `./setup.sh` | Create/rebuild dependencies inside this project's `.venv`. |
| `./build-frontend.sh` | Install frontend development dependencies and rebuild the assets served by Python. |

Lifecycle scripts verify the running instance before signalling its PID and refuse to take over an occupied port. State is stored in `.dihedra/server.json`; the append-only server log is `.dihedra/server.log`. The scripts work from another directory when invoked by their full path. The current directory is not used to find models or state.

The project was renamed from Lattice to **Dihedra**. Its current data directory is `.dihedra/`, including the existing downloaded models and saved runs. Python commands now use `python -m dihedra`; environment variables use the `DIHEDRA_` prefix. Existing `LATTICE_*` configuration variables remain accepted, with `DIHEDRA_*` taking precedence. Existing browser model/run selections are carried forward. Historical run manifests retain their original execution paths as provenance.

For a fresh source checkout, install Python **3.12 or 3.13** first (native arm64 on Apple Silicon), then run `./setup.sh`. The first `./start.sh` also runs setup if needed. No environment activation is required. The source ZIP excludes the platform-specific runtime, virtual environment and model data.

Manual installation:

```bash
./setup.sh
./start.sh
```

`llama-cpp-python` includes native code. If a compatible wheel is unavailable, its installation compiles llama.cpp and needs a C/C++ toolchain (on macOS, Xcode Command Line Tools). The launcher disables compiler caching by default for this build; existing `CMAKE_ARGS` are respected.

Use `./start.sh --port 7780` or `DIHEDRA_PORT=7780 ./start.sh` for another port. Stop the current instance before changing ports. Set `DIHEDRA_DATA_DIR=/your/data/folder` or pass `./start.sh --data-dir /your/data/folder` to choose another data directory. Lifecycle state/logs still live under the project `.dihedra/`, so `./stop.sh` and `./status.sh` need no matching port/data arguments.

To run in the foreground for debugging, stop the background instance and run `.venv/bin/python -m dihedra`. Ctrl+C stops that foreground process; the lifecycle scripts manage instances created by `./start.sh`.

### If you move the project again

Stop it first. Move the entire folder, including `.python` and `.dihedra`. Virtual environments contain absolute paths, so recreate `.venv` at the new location and run `./setup.sh`. Before starting, update the catalog's model paths:

```bash
.venv/bin/python -m dihedra.relocate --old-root /previous/project/location
./start.sh
```

The relocation utility verifies the moved weight files, backs up the catalog under `.dihedra/backups/`, and preserves model/tensor IDs, run history, events and attention arrays. Historical execution manifests remain unchanged. Models imported from external paths stay at those external paths.

## Frontend development

The React source lives in `frontend/src/`. Its components retain the existing CSS classes, Canvas visualizations, element IDs, local selection preferences and saved-run deep links. API responses and inference events have TypeScript interfaces. React owns rendered state, subscriptions and request cleanup; the old global DOM controllers have been removed.

Use **Node.js 22.12 or newer** (Node 24 is verified) for frontend development. From the project root:

```bash
./build-frontend.sh
```

This runs `npm ci` using `frontend/package-lock.json`, checks TypeScript, then builds into `dihedra/static/`. The compiled HTML and hashed assets are included in Git. After changing frontend source, rebuild and refresh the browser; the Python server can keep running. Include both the source changes and the resulting static assets when committing.

For hot reload, first run `./start.sh`, then in another Terminal:

```bash
cd ~/src/dihedra/frontend
npm ci
npm run dev
```

Open **http://127.0.0.1:5173/static/**. Vite proxies `/api` to the Python server on port 7777. Its development-only `/session` proxy obtains FastAPI's existing local-session cookie; Host/Origin checks and backend authorization stay enabled. Use port 7777 for the normal compiled app. Stop Vite with Ctrl+C; use `./stop.sh` for the Python server.

For browser regression tests, build first and run:

```bash
cd ~/src/dihedra/frontend
npm ci
npm run build
npm test
```

The tests start an isolated Python server on port 7782 and store fixtures/runs in ignored `frontend/.test-data/`. They cover path imports, file/folder uploads, numerical inspection (including higher-rank and nonfinite values), scans, comparisons, real generation, cancellation, saved runs, attention downloads, theme switching and all five workspaces at five screen sizes. The download-job UI test stubs job status to avoid downloading another checkpoint; tensor reads, generation and attention use the actual backend.

Trained-model tests use the downloaded local Qwen GGUF/Safetensors files if available. Set `DIHEDRA_E2E_GGUF` and `DIHEDRA_E2E_HF` for other paths. Those tests are skipped when the corresponding weights are absent; the Metal test requires an Apple Silicon Mac with GPU access. Tests use Google Chrome on macOS if installed. Otherwise run `npx playwright install chromium`, or set `DIHEDRA_TEST_BROWSER` to a Chromium executable.

## Load models

Click **Open model**:

- **GGUF file:** open a single quantized Qwen `.gguf` file. Its configuration and tokenizer are embedded; no Safetensors checkpoint or separate tokenizer download is required.
- **Safetensors file:** inspect its stored tensors without loading an inference model.
- **Complete Qwen folder:** enable floating-point inference with `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `model.safetensors` (or its shard index and all referenced shards).
- **Choose files / Choose folder:** copies supported files into app storage. Hidden files and unrelated file types are omitted by the folder picker. A local path reads the original files without copying weights.
- **Reference downloads:** download the official Qwen2.5-0.5B-Instruct as Safetensors (~1 GB), or its official GGUF Q4_K_M (~0.5 GB). Repository commits are resolved before download.

A directory with one GGUF and no Safetensors opens that GGUF. When several GGUF quantizations are present, choose the specific file. Split/multipart GGUF files and big-endian GGUF are not supported in this release.

## Explore actual weights

- Layer navigation and Qwen operation labels linked to actual tensor records.
- Names, shapes, storage types, element counts and file sizes read from the checkpoint.
- Bounded matrix tiles, a numeric view, an accessible value table and row/column navigation.
- Prefix indices for tensors with more than two axes.
- Full scalar values and stored bytes for floating-point data; quantization block bytes and the selected element's block offset for GGUF.
- Visible-tile statistics, finite counts and distribution.
- Maximum or 99th-percentile contrast with explicit clipping counts. Numeric values are unchanged.

GGUF tensor dimensions are translated from GGML order into logical row-major axes. Quantized tiles are decoded by the official `gguf` library in aligned blocks. Each tensor shows its own actual type (for example Q5_0, Q4_K, Q6_K or F32); a Q4_K_M file can contain mixed tensor types. Dequantized values are labeled and do not recover the original pre-quantization floating-point weights.

GGUF can store an output head separately from token embeddings, including when the original floating-point model tied those weights. The app counts stored elements and tensors, so counts can differ across formats without implying a different nominal model size.

## Query

SQLite catalog filters cover tensor name, component, block and size, with counts, totals, ordering and pagination. Scan a selected tensor or two-axis slice for exact statistics and the largest absolute values, then jump back to those coordinates.

Scans are capped at **20 million elements**. Large embedding matrices remain available through exact bounded tiles. GGUF statistics describe the decoded stored values. Query predicates are typed and parameterized; the app does not execute arbitrary SQL or code.

## Inference

- **Safetensors:** Transformers supports local floating-point dense Qwen2/Qwen2.5 and Qwen3 folders. CPU and MPS use float32; CUDA uses float16. Runtime dtype is recorded separately from file storage dtype.
- **GGUF:** llama.cpp executes quantized dense Qwen2/Qwen2.5 and Qwen3 directly, with memory-mapped weights. On Apple Silicon, **Automatic** prefers **Apple Metal**, offloading all model layers (including the output layer), the KV cache and supported operations to the GPU. **CPU** remains selectable. MPS/CUDA choices are available for Safetensors.
- Streaming autoregressive generation with temperature, top-p, seed, chat-template/raw-prompt selection and output limits.
- Actual token IDs, raw full-vocabulary softmax candidates and remaining probability mass, before temperature/top-p sampling.
- Cancellation, durable sequenced events, reconnection, saved run history and JSON export.
- Measured generation duration, first-token latency and output-token throughput. Generation timings exclude initial loading; the exported total includes loading inside the worker.

One run executes at a time. Stop requests take effect after the current load or forward pass. Normal generation is limited to **4,096 total context tokens** and **256 new tokens**. Default parameter limits are **2B for floating-point checkpoints** and **16B stored elements for GGUF**. Set `DIHEDRA_MAX_INFERENCE_PARAMETERS` or `DIHEDRA_MAX_GGUF_PARAMETERS` explicitly for other hardware budgets.

### Apple Silicon Metal

Open your GGUF model, select **Automatic · Metal** or **Apple Metal** in the Playground, and generate. The hardware card identifies the detected GPU; the run badge and exported manifest record the device actually used. This native Metal backend is separate from PyTorch's MPS backend for Safetensors. No floating-point model conversion or extra checkpoint is needed.

The app probes the installed llama.cpp device registry and initializes a Metal backend before advertising GPU availability. Automatic falls back to CPU if no usable Metal device exists or Metal model/context loading fails, and displays the reason with the run. Explicit **Apple Metal** fails instead of silently running on CPU. Device and capture mode are included in the worker's model cache key, so switching CPU/Metal reloads the appropriate context. Capability detection is cached until the app restarts.

Use a native **arm64 Python 3.12/3.13** on Apple Silicon. The pinned source package builds with Metal on macOS; the bundled installation on this Mac is verified. For a runtime installed without Metal, rebuild the pinned package:

```bash
CMAKE_ARGS="-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_CCACHE=OFF" \
  .venv/bin/python -m pip install --upgrade --force-reinstall --no-cache-dir --no-binary=llama-cpp-python llama-cpp-python==0.3.38
```

Restart the app after rebuilding or changing GPU access. A restricted process without Metal access can select CPU; run the launcher from Terminal for ordinary local GPU access. CPU and Metal kernels use different quantized dot products and accumulation precision, so their attention probabilities and generated tokens can differ; a shared seed does not guarantee agreement. Capture and disk writes add overhead; the app reports measured throughput instead of promising a speedup for every prompt/model.

Implementation references: [llama-cpp-python Metal installation](https://github.com/abetlen/llama-cpp-python#installation-configuration), [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), and the [GGML backend API](https://github.com/ggml-org/ggml/blob/master/include/ggml-backend.h). The adapter follows the installed vendored headers and pins their ABI.

## Real attention explorer

1. Open a supported model and go to **Playground**.
2. Enable **Capture attention**. Keep the prompt plus requested output within **128 tokens**.
3. Generate, then open **Attention** (or **Explore attention maps**).
4. Choose a **query token**, **layer**, and **individual query head**. Prefill displays a full causal matrix; decode captures one query over the growing key context.
5. Click a matrix cell or key token to inspect its probability. The inspector shows the row sum, strongest connections and GQA query/KV-head grouping. An exact values table provides keyboard-accessible data.
6. Download the compressed NumPy arrays and manifest with **Download attention arrays**. Saved runs can be inspected later without rerunning inference.

The native GGUF maps are captured from `kq_soft_max` tensors **inside that quantized llama.cpp execution**, on CPU or Metal. They are not attention from a substituted floating-point checkpoint or a reconstruction in a separate model. **Metal offload stays enabled during capture.** Flash attention is disabled so the actual post-softmax matrices remain observable. After the scheduler makes a selected tensor available, the callback copies it with GGML's backend-aware `ggml_backend_tensor_get`; it does not dereference GPU memory as a CPU array. The adapter pins llama-cpp-python 0.3.38 and checks tensor dtype, strides, dimensions and bounded size before copying data.

Each native frame records the actual attention tensor's buffer and device for every layer. The explorer displays that device alongside the selected prefill/decode step, and the attention ZIP retains it under `frames[].tensor_devices`. Run manifests separately record requested/selected device, GPU description, requested layer offload, KV/op offload flags and any CPU fallback reason. The layer count is an offload request; per-layer attention buffer observations are the evidence for where captured tensors live.

Safetensors capture uses Transformers' eager attention implementation and saves the returned probabilities from the same forward pass that produced the output logits. Enabling capture changes the recorded backend from SDPA to eager; numerical differences between kernels/backends are possible and are retained in provenance.

All layers and query heads are captured without averaging. Maps distinguish prefill/decode, query positions, key positions and token IDs. Native padded KV slots are removed only after validating normalization over real keys. Capture checks probability bounds, row sums and the causal mask.

Capture has a **128-token context cap and 64 MiB retained-array budget**. Larger layer/head configurations may need shorter prompts or fewer output tokens. Limits are checked before the attention forward pass. Capturing and saving arrays adds runtime overhead. Block-output activation summaries remain available on Safetensors; GGUF currently provides native attention rather than activation summaries.

Only evaluated tokens appear as attention queries. A token sampled at the end of generation has no subsequent attention row unless another forward pass consumes it. Square-root contrast changes colors, not stored probabilities. Attention is a routing observation, not a causal explanation of the answer.

The JSON run export contains events and frame references. Attention arrays are a separate ZIP containing `manifest.json` and one NPZ per step; each NPZ has `layer_0`, `layer_1`, etc., with shape **[query_heads, query_positions, key_positions]** and float32 probabilities.

Local links support `/?run=RUN_ID&view=attention` for opening a saved capture.

## Compare checkpoints

Select checkpoint B to compare matching raw tensor names and shapes, after checking key architecture dimensions. A/B share a color scale; B−A uses its own labeled scale. Inspect a coordinate by pointer or keyboard, with tile-level mean/max absolute difference.

Use related checkpoints with matching axes and naming conventions. Automatic cross-format alignment is not enabled. GGUF comparisons use decoded stored values.

## Persistence and local boundaries

The default `.dihedra/` directory contains the catalog, runs, attention artifacts, uploads and optional reference checkpoints. Original paths are read-only. Source sizes/mtimes are checked before reads and inference; reopen a source after changing it. Fingerprints are labeled metadata fingerprints, not full weight-content hashes. Exports also record configuration/tokenizer or embedded-template hashes, backend versions, device, dtype and generation/capture choices. Seeds do not guarantee identical results across devices or kernels.

Floating-point tiles use float64 transport, which exactly represents F16/BF16/F32 weights. Very large integer tensors can exceed JavaScript's exact integer range; use full scalar strings and bytes for those.

The server binds to loopback, uses local sessions and Host/Origin checks, and disables cross-origin API access. It does not execute repository custom code or load pickle files. Hosted multi-user deployment requires its own authorization and storage design.

## Validation

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q

# Also exercise the actual GPU on an Apple Silicon Mac with Metal access:
DIHEDRA_TEST_METAL=1 .venv/bin/python -m pytest -q
```

The tests cover Safetensors and GGUF values, an independent Q4 block decoder, scalar bytes, ranks, nonfinite values, filters, source changes, shard/upload validation, authentication, comparison, generation/cancellation, attention budgets and artifact downloads.

Lifecycle tests cover background startup, duplicate starts, status, graceful/idempotent stop, occupied ports and stale PIDs belonging to unrelated processes. Relocation tests preserve IDs, tensor values and historical records, and reject changed model files before updating the catalog. All 18 tests also pass from the standalone project's private environment with the original chat `work` directory temporarily unavailable. The migration preserved both downloaded models, 14 existing runs, 474 events and all 210 attention files; a new trained Qwen Metal run verified inference and capture after the move.

Transformers attention is checked against an independent eager forward pass for every layer and head of a tiny numerical fixture. Native Q4 attention is checked against a separate model reconstructed from the quantized weights, within stated floating-point tolerance. The Metal integration test switches CPU → Metal → Automatic → CPU in one worker, checks actual Metal buffers, compares every captured layer/head/step against CPU within 0.002 absolute/relative tolerance, and verifies greedy generation with capture enabled/disabled. Missing-device and context-failure tests check automatic fallback and explicit-Metal failure. Numerical fixtures are randomly initialized and are not presented as trained language models.

The complete suite passes on this Mac, including real Metal integration. The trained official Qwen2.5-0.5B-Instruct and Q4_K_M checkpoints were separately run through the API and browser. Both generated “The capital of France is Paris.” Their captures contain 24 layers and 14 query heads with correct prefill/decode dimensions. Native GGUF execution and capture are verified on the Apple M5 Max GPU as well as CPU. The five workspaces were checked at 1,360, 1,024, 736, 375 and 320 pixels. Safetensors MPS/CUDA require separate hardware-specific validation.

## Implementation map

```text
dihedra/catalog.py       # persistent tensor records, tiles, scans
dihedra/gguf_reader.py   # GGUF metadata and bounded block decoding
dihedra/native_gguf.py   # native quantized generation and softmax callback
dihedra/native_runtime.py # Metal discovery and pinned GGML backend functions
dihedra/attention.py     # capture budgets, validation and durable arrays
dihedra/inference.py     # worker lifecycle, Transformers execution, events
dihedra/app.py           # API, local sessions, files, downloads and SSE
frontend/src/            # React components, hooks and typed API client
frontend/tests/          # browser regression tests and small numerical fixtures
dihedra/static/          # compiled Vite assets served by FastAPI
```

The source archive excludes virtual environments, node_modules, browser test output, checkpoints, imports, databases and run history. Compiled frontend assets are included. The installed local app retains those in `.dihedra/`. Dependencies and bundled icons retain their respective licenses; see `THIRD-PARTY-NOTICES.txt` for Lucide.
