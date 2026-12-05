import { useEffect, useState } from "react";
import { Cpu, Play } from "lucide-react";
import { canonical, message, n, val } from "../api";
import { useDihedra } from "../workspace";
import type { Device, Generation } from "../types";
import { Blocks, ErrorMessage } from "./common";

export function Playground() {
  const {
    model,
    tensors,
    layer,
    view,
    setView,
    runs,
    runtime,
    openRun,
    chooseTensor,
    inspectAttention,
    notify,
  } = useDihedra();
  const [form, setForm] = useState<Generation>({
    prompt: "Explain in one sentence why the sky is blue.",
    temperature: 0.7,
    top_p: 0.95,
    max_new_tokens: 64,
    context_length: 4096,
    attention_context_length: 128,
    attention_max_bytes: 64 * 1024 ** 2,
    seed: 42,
    device: "auto",
    chat: true,
    trace_layers: [],
    capture_attention: true,
    capture_lens: true,
    compare_quantized: "",
  });
  const [capture, setCapture] = useState(true),
    [historyLoading, setHistoryLoading] = useState(false);
  const gguf = model?.format === "gguf",
    metal = runtime?.gguf.metal;
  useEffect(() => {
    setForm((old) => ({
      ...old,
      context_length: runtime?.generation.context_length ?? 4096,
      attention_context_length:
        runtime?.generation.attention_context_length ?? 128,
      attention_max_bytes:
        runtime?.generation.attention_max_bytes ?? 64 * 1024 ** 2,
      max_new_tokens: runtime?.generation.max_new_tokens ?? 64,
      // Capture starts on only where it is tested for the architecture.
      capture_attention:
        Boolean(model?.capabilities.attention && model.capabilities.verified) &&
        (runtime?.generation.max_new_tokens ?? 64) <
          (runtime?.generation.attention_context_length ?? 128),
      capture_lens: Boolean(
        model?.capabilities.lens && model.capabilities.verified,
      ),
      chat: Boolean(model?.has_chat_template),
      device: (model?.format === "gguf"
        ? ["auto", "cpu", "metal"]
        : ["auto", "cpu", "mps", "cuda"]
      ).includes(old.device)
        ? old.device
        : "auto",
    }));
    setCapture(
      Boolean(model?.capabilities.activations && model.capabilities.verified),
    );
  }, [
    model?.id,
    runtime?.generation.context_length,
    runtime?.generation.max_new_tokens,
    runtime?.generation.attention_context_length,
    runtime?.generation.attention_max_bytes,
  ]);
  useEffect(() => {
    if (runs.run) {
      const saved = runs.run;
      setForm((old) => ({
        ...old,
        ...saved.settings,
        context_length: saved.settings.context_length ?? old.context_length,
        capture_lens: saved.settings.capture_lens ?? old.capture_lens,
        prompt: saved.prompt,
      }));
    }
  }, [runs.run?.id]);
  const update = <K extends keyof Generation>(key: K, value: Generation[K]) =>
    setForm((old) => ({ ...old, [key]: value }));
  const manifest = runs.run?.manifest,
    metrics = runs.run?.metrics;
  const event = runs.tokens[runs.tokenIndex],
    activation = event?.activations?.find((a) => a.layer === layer);
  const deviceLabel = (device: string) =>
    ({ metal: "Metal", cpu: "CPU", mps: "MPS", cuda: "CUDA" })[device] ||
    device;
  const gpu = form.device !== "cpu" && metal?.available;
  const requestedContext = form.context_length ?? 4096;
  const declaredContext = Number(model?.config.max_position_embeddings);
  const modelContext =
    Number.isFinite(declaredContext) && declaredContext > 0
      ? Math.min(requestedContext, declaredContext)
      : requestedContext;
  const attentionContext =
    form.attention_context_length ??
    runtime?.generation.attention_context_length ??
    128;
  const attentionBytes =
    form.attention_max_bytes ??
    runtime?.generation.attention_max_bytes ??
    64 * 1024 ** 2;
  const effectiveContext = form.capture_attention
    ? Math.min(modelContext, attentionContext)
    : modelContext;
  const loadSaved = async (id: string) => {
    if (!id) return;
    setHistoryLoading(true);
    try {
      await openRun(id);
    } catch (error) {
      notify(message(error));
    } finally {
      setHistoryLoading(false);
    }
  };
  return (
    <section data-view="playground" hidden={view !== "playground"}>
      <div className="la-playgrid">
        <div>
          <div className="la-row la-between">
            <h2>Start with a prompt.</h2>
            <span
              className="la-tag"
              id="engine-status"
              title={manifest?.hardware?.description}
            >
              {manifest
                ? `${deviceLabel(manifest.device)} · ${manifest.dtype.replace("torch.", "")}`
                : gguf
                  ? "Native GGUF"
                  : "Local inference"}
            </span>
          </div>
          <div id="inference-notice" className="la-status">
            {model?.inference_ready
              ? gguf
                ? `Local ${model.family} GGUF · llama.cpp validates runtime compatibility when loading.`
                : "Complete local checkpoint · weights are loaded into the inference worker on the first run."
              : model?.inference_reasons.join(" ")}
          </div>
          <label htmlFor="prompt" style={{ marginTop: 15 }}>
            Your prompt
          </label>
          <textarea
            id="prompt"
            value={form.prompt}
            onChange={(event) => update("prompt", event.target.value)}
          />
          <div className="la-controls">
            <label>
              Temperature
              <input
                id="temperature"
                type="number"
                value={form.temperature}
                min={0}
                max={2}
                step={0.1}
                onChange={(e) => update("temperature", +e.target.value)}
              />
            </label>
            <label>
              Top-p
              <input
                id="top-p"
                type="number"
                value={form.top_p}
                min={0.01}
                max={1}
                step={0.05}
                onChange={(e) => update("top_p", +e.target.value)}
              />
            </label>
            <label>
              Context window
              <input
                id="context-length"
                type="number"
                min={1}
                step={1}
                value={requestedContext}
                onChange={(e) => update("context_length", +e.target.value)}
              />
            </label>
            <label>
              Max new tokens
              <input
                id="max-tokens"
                type="number"
                value={form.max_new_tokens}
                min={1}
                max={Math.max(1, effectiveContext)}
                step={1}
                onChange={(e) => update("max_new_tokens", +e.target.value)}
              />
            </label>
            <label>
              Seed
              <input
                id="seed"
                type="number"
                value={form.seed}
                min={0}
                max={4294967295}
                onChange={(e) => update("seed", +e.target.value)}
              />
            </label>
            <label>
              Device
              <select
                id="device"
                value={form.device}
                onChange={(e) => update("device", e.target.value as Device)}
              >
                <option value="auto">
                  {gguf && metal?.available ? "Automatic · Metal" : "Automatic"}
                </option>
                <option
                  value="metal"
                  hidden={!gguf}
                  disabled={!gguf || metal?.available === false}
                >
                  Apple Metal
                </option>
                <option value="cpu">CPU</option>
                <option value="mps" hidden={gguf} disabled={gguf}>
                  Apple MPS
                </option>
                <option value="cuda" hidden={gguf} disabled={gguf}>
                  CUDA
                </option>
              </select>
            </label>
          </div>
          <div
            className="la-runtime"
            id="runtime-info"
            role="status"
            hidden={!gguf}
            data-accelerated={Boolean(gpu)}
          >
            <Cpu aria-hidden="true" />
            <div>
              <strong id="runtime-title">
                {gpu ? `${metal?.description} · Metal` : "Native CPU inference"}
              </strong>
              <span id="runtime-detail">
                {gpu
                  ? "Quantized inference on your GPU. Attention capture is available when supported by the model adapter."
                  : form.device === "cpu"
                    ? "CPU selected. Attention capture is available when supported by the model adapter."
                    : metal?.reason ||
                      "Automatic checks for Metal when loading; CPU is available as a fallback."}
              </span>
            </div>
          </div>
          <div className="la-row">
            <label className="la-check">
              <input
                type="checkbox"
                id="chat"
                checked={form.chat}
                disabled={!model?.has_chat_template}
                onChange={(e) => update("chat", e.target.checked)}
              />
              Chat template
            </label>
            <label className="la-check">
              <input
                type="checkbox"
                id="capture"
                checked={capture && Boolean(model?.capabilities.activations)}
                disabled={!model?.capabilities.activations}
                title={model?.capabilities.activations_reason}
                onChange={(e) => setCapture(e.target.checked)}
              />
              Capture selected block’s activations
            </label>
          </div>
          <p
            className="la-note"
            id="capture-untested"
            hidden={
              !model ||
              model.capabilities.verified ||
              !(model.capabilities.attention || model.capabilities.lens)
            }
            style={{ marginTop: 12 }}
          >
            <strong>Capture is untested for {model?.family}.</strong>It is off
            by default. Dihedra checks what it captures and stops the run if the
            values are wrong, so turn capture off again if a run fails.
          </p>
          <label className="la-check" style={{ marginTop: 12 }}>
            <input
              type="checkbox"
              id="capture-attention"
              checked={form.capture_attention}
              disabled={!model?.capabilities.attention}
              title={model?.capabilities.attention_reason}
              onChange={(e) => update("capture_attention", e.target.checked)}
            />
            Capture attention
          </label>
          <div className="la-controls" hidden={!form.capture_attention}>
            <label>
              Attention token limit
              <input
                id="attention-max-tokens"
                type="number"
                min={1}
                step={1}
                value={attentionContext}
                onChange={(e) =>
                  update("attention_context_length", +e.target.value)
                }
              />
            </label>
            <label>
              Attention memory (MiB)
              <input
                id="attention-memory-mib"
                type="number"
                min={1}
                step={1}
                value={attentionBytes / 1024 ** 2}
                onChange={(e) =>
                  update("attention_max_bytes", +e.target.value * 1024 ** 2)
                }
              />
            </label>
          </div>
          <p className="la-small la-muted" hidden={!form.capture_attention}>
            This budget covers uncompressed retained capture arrays. Model
            weights, KV cache, temporary copies, and runtime buffers use
            additional memory. Longer captures grow roughly quadratically with
            token count.
          </p>
          <p className="la-small la-muted" style={{ margin: "6px 0 0" }}>
            {model?.capabilities.attention
              ? "Saving attention adds overhead. Turn capture off for faster generation."
              : model?.capabilities.attention_reason}
          </p>
          <label className="la-check" style={{ marginTop: 12 }}>
            <input
              type="checkbox"
              id="capture-lens"
              checked={Boolean(form.capture_lens && model?.capabilities.lens)}
              disabled={!model?.capabilities.lens}
              title={model?.capabilities.lens_reason}
              onChange={(e) => update("capture_lens", e.target.checked)}
            />
            Capture logit lens
          </label>
          <p
            className="la-small la-muted"
            id="lens-note"
            style={{ margin: "6px 0 0" }}
          >
            {model?.capabilities.lens
              ? "Reads every block’s output as a next-token prediction. Each token takes one extra pass through the output layer per block."
              : model?.capabilities.lens_reason}
          </p>
          <label
            style={{ display: "grid", gap: 4, marginTop: 12, fontSize: 12 }}
          >
            Compare with a quantized copy
            <select
              id="compare-quantized"
              value={
                model?.format === "safetensors"
                  ? form.compare_quantized || ""
                  : ""
              }
              disabled={model?.format !== "safetensors"}
              onChange={(e) => update("compare_quantized", e.target.value)}
            >
              <option value="">Off</option>
              {["Q8_0", "Q5_1", "Q5_0", "Q4_1", "Q4_0"].map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <p
            className="la-small la-muted"
            id="compare-note"
            style={{ margin: "6px 0 0" }}
          >
            {model?.format === "safetensors"
              ? "After generating, reads the response again with the weights rounded in memory and shows what moved under Quantized. The next run loads the model again."
              : "Needs a Safetensors model: its weights are rounded in memory."}
          </p>
          <p className="la-small la-muted" id="context-budget">
            This run can use {n(effectiveContext)} tokens for prompt and output
            combined.
            {form.capture_attention
              ? " Turn off attention capture to use longer contexts, or raise its token and memory budgets."
              : declaredContext > 0 && requestedContext > declaredContext
                ? " Limited by the model’s declared context window."
                : " Larger context windows use more memory."}
          </p>
          <div className="la-row" style={{ margin: "18px 0" }}>
            <button
              className="la-button la-primary"
              id="run"
              disabled={!model?.inference_ready || runs.busy || historyLoading}
              onClick={() => {
                if (model)
                  void runs.generate(model.id, {
                    ...form,
                    capture_lens: Boolean(
                      form.capture_lens && model.capabilities.lens,
                    ),
                    compare_quantized:
                      (model.format === "safetensors" &&
                        form.compare_quantized) ||
                      null,
                    trace_layers:
                      capture &&
                      model.capabilities.activations &&
                      layer !== null
                        ? [layer]
                        : [],
                  });
              }}
            >
              <Play aria-hidden="true" />
              Generate
            </button>
            <button
              className="la-button"
              id="stop"
              disabled={
                !runs.busy || runs.starting || runs.run?.status === "cancelling"
              }
              onClick={() => void runs.cancel()}
            >
              Stop
            </button>
            <a
              className="la-button"
              id="export"
              hidden={!runs.run}
              href={runs.run ? `/api/runs/${runs.run.id}/export` : undefined}
            >
              Export run JSON
            </a>
          </div>
          <div className="la-status" id="run-status" role="status">
            {historyLoading ? "Loading saved run…" : runs.status}
          </div>
          <ErrorMessage id="run-error">{runs.error}</ErrorMessage>
          <div className="la-response" id="response" aria-live="polite">
            {runs.run?.response}
          </div>
          <div className="la-row la-small la-muted" id="metrics">
            {metrics && (
              <>
                <span>{metrics.output_tokens} output tokens</span>
                <span>{metrics.tokens_per_second.toFixed(2)} tok/s</span>
                <span>{metrics.generation_seconds.toFixed(2)}s generation</span>
                {metrics.first_token_seconds !== null && (
                  <span>
                    {metrics.first_token_seconds.toFixed(2)}s to first token
                  </span>
                )}
              </>
            )}
          </div>
          <p
            className="la-status"
            id="device-fallback"
            role="status"
            hidden={!manifest?.fallback_reason}
          >
            {manifest?.fallback_reason
              ? `Running on CPU · ${manifest.fallback_reason}`
              : ""}
          </p>
          <div className="la-note la-learn" style={{ marginTop: 20 }}>
            <strong>Weights stay. Activations change.</strong>These activations
            come from the actual forward pass that produced each output token.
            Enable attention capture to inspect real maps by token, layer and
            head.
          </div>
          <label style={{ marginTop: 18 }}>
            Saved runs
            <select
              id="run-history"
              className="la-runhistory"
              value={runs.run?.id || ""}
              disabled={runs.busy || historyLoading}
              onChange={(e) => void loadSaved(e.target.value)}
            >
              <option value="">Select a saved run</option>
              {runs.history.map((run) => (
                <option value={run.id} key={run.id}>
                  {run.model_name} ·{" "}
                  {new Date(run.created_at * 1000).toLocaleString()} ·{" "}
                  {run.status}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="la-runbox">
          <div className="la-row la-between">
            <h2>Inside the next token</h2>
            <span className="la-tag" id="token-count">
              {n(runs.tokens.length)} output tokens
            </span>
          </div>
          <div className="la-tokens la-scrolltokens" id="tokens">
            {runs.tokens.map((token, i) => (
              <button
                key={`${token.seq}`}
                aria-pressed={i === runs.tokenIndex}
                aria-label={`Output position ${token.position}, token ID ${token.token_id}: ${token.token}`}
                onClick={() => runs.setTokenIndex(i)}
              >
                {token.token.replace(/\n/g, "↵")}
              </button>
            ))}
          </div>
          <div className="la-row la-between">
            <span className="la-eyebrow">Transformer block</span>
            <span className="la-small la-muted" id="trace-layer">
              {layer === null ? "No block selected" : `Block ${layer}`}
            </span>
          </div>
          <Blocks trace />
          <div className="la-stage">
            <div>
              <span>Phase / output position</span>
              <strong id="phase">
                {event ? `${event.phase} / ${event.position}` : "—"}
              </strong>
            </div>
            <div>
              <span>Context position</span>
              <strong id="context-position">
                {event?.context_position ?? "—"}
              </strong>
            </div>
            <div>
              <span>Block output RMS</span>
              <strong id="rms">
                {activation
                  ? val(activation.rms)
                  : event
                    ? "Not captured"
                    : "—"}
              </strong>
            </div>
            <div>
              <span>Block output mean</span>
              <strong id="activation-mean">{val(activation?.mean)}</strong>
            </div>
          </div>
          <div className="la-eyebrow">Raw next-token probabilities</div>
          <p className="la-small la-muted" style={{ margin: "8px 0" }}>
            Full-vocabulary softmax, before temperature and top-p.
          </p>
          <div id="probabilities">
            {event ? (
              [
                ...event.candidates,
                { text: "Other", probability: event.other_probability },
              ].map((candidate, i) => (
                <div className="la-prob" key={i}>
                  <span>{candidate.text}</span>
                  <span className="la-probtrack">
                    <b
                      style={{
                        width: `${Math.max(0, Math.min(100, candidate.probability * 100))}%`,
                      }}
                    />
                  </span>
                  <span>{(candidate.probability * 100).toFixed(2)}%</span>
                </div>
              ))
            ) : (
              <p className="la-small la-muted">
                Generate a response to inspect its real token probabilities.
              </p>
            )}
          </div>
          <button
            className="la-button"
            id="back-to-weights"
            style={{ marginTop: 18 }}
            onClick={() => {
              const choice =
                tensors.find(
                  (t) =>
                    t.layer === layer &&
                    canonical(t).endsWith("mlp.up_proj.weight"),
                ) || tensors.find((t) => t.layer === layer);
              if (choice) {
                chooseTensor(choice);
                setView("explore");
              }
            }}
          >
            Inspect this block’s weights →
          </button>
          <button
            className="la-button"
            id="inspect-attention"
            style={{ marginTop: 12 }}
            onClick={() => inspectAttention()}
          >
            Explore attention maps →
          </button>
          <button
            className="la-button"
            id="inspect-lens"
            style={{ marginTop: 12 }}
            onClick={() => setView("lens")}
          >
            Watch this token form, block by block →
          </button>
          <details className="la-small la-muted" style={{ marginTop: 18 }}>
            <summary>Run provenance</summary>
            <pre
              id="manifest"
              style={{
                whiteSpace: "pre-wrap",
                overflowWrap: "anywhere",
                fontSize: 10,
              }}
            >
              {JSON.stringify(manifest || {}, null, 2)}
            </pre>
          </details>
        </div>
      </div>
    </section>
  );
}
