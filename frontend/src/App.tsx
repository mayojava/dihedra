import {
  Database,
  Search,
  FolderOpen,
  GitCompareArrows,
  Layers,
  MessageSquare,
  Network,
  Scale,
  Scan,
} from "lucide-react";
import { message, n } from "./api";
import { useDihedra, WorkspaceProvider } from "./workspace";
import { Explore } from "./components/Explore";
import { Playground } from "./components/Playground";
import { Drift } from "./components/Drift";
import { Lens } from "./components/Lens";
import { Attention } from "./components/Attention";
import { Compare } from "./components/Compare";
import { Query } from "./components/Query";
import { ModelDialog } from "./components/ModelDialog";
import { ModelProfile } from "./components/ModelProfile";
import type { View } from "./types";

const titles: Record<View, [string, string, string]> = {
  explore: [
    "The model observatory",
    "A model. Made visible.",
    "Follow the structure. Inspect the numbers. Run an experiment.",
  ],
  playground: [
    "The prompt laboratory",
    "From a prompt to a prediction.",
    "Real local generation, linked to the tensors you inspect.",
  ],
  drift: [
    "Original against quantized",
    "One answer, read twice.",
    "The same tokens through the model and through a copy with rounded weights.",
  ],
  lens: [
    "The logit lens",
    "Watch an answer form.",
    "Read every block’s best guess for the next token, from the first block to the last.",
  ],
  attention: [
    "The attention observatory",
    "See context connect.",
    "Explore real token-to-token attention, one layer and one head at a time.",
  ],
  compare: [
    "The comparison workspace",
    "Make the differences visible.",
    "Align a tensor. Compare the values. Inspect the change.",
  ],
  query: [
    "The parameter catalog",
    "Find the numbers that matter.",
    "Query real tensor metadata and inspect numerical outliers.",
  ],
};
const navigation = [
  { view: "explore", label: "Explore", Icon: Scan },
  { view: "playground", label: "Playground", Icon: MessageSquare },
  { view: "lens", label: "Lens", Icon: Layers },
  { view: "drift", label: "Quantized", Icon: Scale },
  { view: "attention", label: "Attention", Icon: Network },
  { view: "compare", label: "Compare", Icon: GitCompareArrows },
  { view: "query", label: "Query", Icon: Database },
] as const;
function Shell() {
  const {
    models,
    model,
    view,
    setView,
    guided,
    setGuided,
    loading,
    toast,
    notify,
    openModels,
    chooseModel,
    runs,
  } = useDihedra();
  const title = titles[view],
    config = model?.config;
  return (
    <div id="dihedra-app" data-guided={String(guided)}>
      <header className="la-top">
        <div className="la-brand">
          <span className="la-mark" aria-hidden="true">
            {Array.from({ length: 9 }, (_, i) => (
              <b key={i} />
            ))}
          </span>
          Dihedra
        </div>
        <div className="la-model">
          <select
            id="model-picker"
            aria-label="Active local model"
            value={model?.id || ""}
            disabled={loading || runs.busy || !models.length}
            onChange={(event) =>
              void chooseModel(event.target.value).catch((error) =>
                notify(message(error)),
              )
            }
          >
            {!model && (
              <option value="">
                {loading ? "Loading local models…" : "No model loaded"}
              </option>
            )}
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
          <span className="la-tag" id="model-dtype">
            {model
              ? model.format === "gguf"
                ? `GGUF · ${model.quantization}`
                : model.dtypes.join(" / ")
              : "Local"}
          </span>
        </div>
        <div className="la-spacer" />
        <span className="la-tag">
          <span className="la-dot" />
          Real model data
        </span>
        <button
          className="la-button"
          id="browse-models"
          onClick={() => openModels("hub")}
        >
          <Search aria-hidden="true" /> Browse models
        </button>
        <button
          className="la-button"
          id="open-model"
          disabled={loading && !model}
          onClick={() => openModels()}
        >
          <FolderOpen aria-hidden="true" />
          Open model
        </button>
      </header>
      <div className="la-toast" id="toast" role="status" hidden={!toast}>
        {toast}
      </div>
      <div className="la-layout">
        <nav className="la-nav" aria-label="Workspaces">
          {navigation.map(({ view: name, label, Icon }) => (
            <button
              key={name}
              data-nav={name}
              aria-current={view === name ? "page" : undefined}
              onClick={() => setView(name)}
            >
              <Icon aria-hidden="true" />
              {label}
            </button>
          ))}
        </nav>
        <main className="la-main">
          <div className="la-heading">
            <div>
              <div className="la-eyebrow" id="kicker">
                {title[0]}
              </div>
              <h1 id="title">{title[1]}</h1>
              <p id="subtitle">{title[2]}</p>
            </div>
            <div className="la-mode" aria-label="Explanation detail">
              {[true, false].map((value) => (
                <button
                  key={String(value)}
                  data-mode={String(value)}
                  aria-pressed={guided === value}
                  onClick={() => setGuided(value)}
                >
                  {value ? "Guided" : "Expert"}
                </button>
              ))}
            </div>
          </div>
          <div className="la-metadata" id="metadata">
            {model
              ? [
                  [n(model.parameters), "stored parameters"],
                  [n(model.tensor_count), "tensors"],
                  [model.layers.length, "blocks"],
                  [config?.hidden_size || "—", "hidden size"],
                  [
                    config?.num_attention_heads
                      ? `${config.num_attention_heads} Q / ${config.num_key_value_heads || config.num_attention_heads} KV`
                      : "—",
                    "heads",
                  ],
                ].map(([value, label]) => (
                  <span key={String(label)}>
                    <strong>{value}</strong>
                    {" " + label}
                  </span>
                ))
              : loading
                ? "Reading the local model catalog…"
                : "GGUF and Safetensors · local model inference"}
          </div>
          <p
            className="la-small la-muted"
            id="format-note"
            hidden={model?.format !== "gguf"}
          >
            Quantized GGUF · Values are dequantized from stored blocks. A
            separate output head can increase the stored-element count.
          </p>
          {model && (
            <ModelProfile id="loaded-model-profile" profile={model.profile} />
          )}
          <section
            id="welcome"
            className="la-welcome"
            hidden={Boolean(model) || loading}
          >
            <div className="la-eyebrow">Start with local weights</div>
            <h2>
              Your models.
              <br />
              Under the lens.
            </h2>
            <p>
              Open a GGUF or Safetensors file to explore its actual parameters,
              or a complete Transformers model folder to inspect and run it.
              Your files stay on this computer.
            </p>
            <div className="la-row">
              <button
                className="la-button la-primary"
                id="welcome-open"
                onClick={() => openModels()}
              >
                Open a model →
              </button>
              <button
                className="la-button"
                id="welcome-download"
                onClick={() => openModels("hub")}
              >
                Browse Hugging Face →
              </button>
            </div>
          </section>
          <div id="workspaces" hidden={!model}>
            <Explore />
            <Playground />
            <Lens />
            <Drift />
            <Attention />
            <Compare />
            <Query />
          </div>
        </main>
      </div>
      <footer className="la-foot">
        <span>
          <span className="la-dot" />
          Local files · real weights &amp; inference · no synthetic data
        </span>
        <span id="footer-model">
          {model
            ? `${model.family} · ${(model.storage_bytes / 1024 ** 3).toFixed(2)} GiB on disk`
            : "Open a model to begin"}
        </span>
      </footer>
      <ModelDialog />
    </div>
  );
}
export function App() {
  return (
    <WorkspaceProvider>
      <Shell />
    </WorkspaceProvider>
  );
}
