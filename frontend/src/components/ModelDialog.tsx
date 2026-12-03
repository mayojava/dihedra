import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { api, message, n, terminal } from "../api";
import { useDihedra } from "../workspace";
import type { Download, Model } from "../types";
import { ErrorMessage } from "./common";
import { HubBrowser } from "./HubBrowser";

export function ModelDialog() {
  const {
    models,
    modal,
    setModal,
    modelDialogTab,
    setModelDialogTab,
    chooseModel,
    refreshModels,
    notify,
    runs,
    downloadRequested,
    booted,
  } = useDihedra();
  const [path, setPath] = useState(""),
    [status, setStatus] = useState(""),
    [error, setError] = useState(""),
    [importing, setImporting] = useState(false);
  const [progress, setProgress] = useState<number | null>(null),
    [download, setDownload] = useState<Download>({ status: "idle" });
  const dialog = useRef<HTMLDivElement>(null),
    pathField = useRef<HTMLInputElement>(null),
    files = useRef<HTMLInputElement>(null),
    folder = useRef<HTMLInputElement>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null),
    xhr = useRef<XMLHttpRequest | null>(null),
    active = useRef(true),
    handled = useRef(0);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
      if (timer.current) clearTimeout(timer.current);
      xhr.current?.abort();
    };
  }, []);
  useLayoutEffect(() => {
    if (!modal) return;
    const previous = document.activeElement as HTMLElement | null;
    return () => previous?.focus();
  }, [modal]);
  useEffect(() => {
    if (modal && modelDialogTab === "local") pathField.current?.focus();
  }, [modal, modelDialogTab]);
  const imported = async (value: Model) => {
    await refreshModels();
    if (runs.current.current && !terminal(runs.current.current.status)) {
      notify("Model imported. Stop the active run before switching to it.");
      return;
    }
    await chooseModel(value.id);
    setModal(false);
    notify(`Opened ${value.name}: ${n(value.tensor_count)} real tensors.`);
  };
  const poll = async (apply = true) => {
    if (timer.current) clearTimeout(timer.current);
    try {
      const value = await api<Download>("/downloads/qwen");
      if (!active.current) return;
      setDownload(value);
      if (value.status === "downloading")
        timer.current = setTimeout(() => void poll(true), 1500);
      else if (apply && value.status === "completed" && value.model_id) {
        const values = await refreshModels();
        if (!(runs.current.current && !terminal(runs.current.current.status))) {
          const model = values.find((m) => m.id === value.model_id);
          if (model) {
            await chooseModel(model.id);
            setModal(false);
          }
        }
      }
    } catch (error) {
      if (active.current) {
        setDownload({ status: "failed", error: message(error) });
      }
    }
  };
  useEffect(() => {
    if (booted) void poll(false);
  }, [booted]);
  const startDownload = async (format: "safetensors" | "gguf") => {
    setModal(true);
    setError("");
    setDownload({ status: "downloading", started_at: Date.now() / 1000 });
    try {
      await api("/downloads/qwen", { format });
      await poll();
    } catch (error) {
      setDownload({ status: "failed", error: message(error) });
    }
  };
  useEffect(() => {
    if (downloadRequested > handled.current) {
      handled.current = downloadRequested;
      void startDownload("safetensors");
    }
  }, [downloadRequested]);
  const openPath = async () => {
    setError("");
    setImporting(true);
    setStatus("Validating model files…");
    try {
      await imported(await api<Model>("/models", { path }));
      setStatus("Model indexed.");
    } catch (error) {
      setError(message(error));
      setStatus("");
    } finally {
      setImporting(false);
    }
  };
  const upload = (values: File[]) => {
    if (!values.length) return;
    setError("");
    setStatus("Uploading files to local storage…");
    setProgress(0);
    const data = new FormData();
    for (const file of values) {
      if (
        file.name.startsWith(".") ||
        file.webkitRelativePath
          .split("/")
          .some((part) => part.startsWith(".")) ||
        !/\.(gguf|json|safetensors|txt|model|jinja|tiktoken)$/i.test(file.name)
      )
        continue;
      data.append("files", file, file.webkitRelativePath || file.name);
    }
    if (!data.has("files")) {
      setProgress(null);
      setError("No supported model files selected.");
      return;
    }
    xhr.current?.abort();
    const request = new XMLHttpRequest();
    xhr.current = request;
    request.open("POST", "/api/models/upload");
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        setProgress((event.loaded / event.total) * 100);
        if (event.loaded === event.total)
          setStatus("Files copied. Validating and indexing…");
      }
    };
    request.onload = async () => {
      try {
        const value = JSON.parse(request.responseText) as Model & {
          detail?: string;
        };
        if (request.status >= 400) throw Error(value.detail || "Import failed");
        setStatus("Model indexed.");
        await imported(value);
      } catch (error) {
        if (active.current) setError(message(error));
      } finally {
        if (active.current) setProgress(null);
      }
    };
    request.onerror = () => {
      setError("Upload connection failed.");
      setProgress(null);
    };
    request.send(data);
  };
  const downloading = download.status === "downloading";
  const downloadText = downloading
    ? `Downloading official checkpoint… ${Math.max(0, Math.floor(Date.now() / 1000 - (download.started_at || Date.now() / 1000)))}s elapsed`
    : download.status === "completed"
      ? "Download complete. Model is ready."
      : download.status === "failed"
        ? `Download failed: ${download.error}`
        : "";
  return (
    <div
      className="la-dialogback"
      id="model-modal"
      hidden={!modal}
      ref={dialog}
      onClick={(event) => {
        if (event.target === event.currentTarget) setModal(false);
      }}
      onKeyDown={(event) => {
        if (event.key === "Escape") setModal(false);
        if (event.key === "Tab") {
          const focusable = [
            ...(dialog.current?.querySelectorAll<HTMLElement>(
              "button,input,select,summary,a[href],[tabindex='0']",
            ) || []),
          ].filter(
            (el) =>
              !el.hidden &&
              !(el as HTMLInputElement).disabled &&
              el.offsetParent,
          );
          const first = focusable[0],
            last = focusable.at(-1);
          if (event.shiftKey && document.activeElement === first) {
            event.preventDefault();
            last?.focus();
          } else if (!event.shiftKey && document.activeElement === last) {
            event.preventDefault();
            first?.focus();
          }
        }
      }}
    >
      <section
        className={`la-dialog ${modelDialogTab === "hub" ? "la-dialog--hub" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby="model-modal-title"
      >
        <div className="la-row la-between">
          <span className="la-eyebrow">Your model library</span>
          <button
            className="la-button la-quiet"
            id="close-modal"
            onClick={() => setModal(false)}
          >
            Close ×
          </button>
        </div>
        <h2 id="model-modal-title">
          {modelDialogTab === "hub"
            ? "Bring a model into focus."
            : "Open a model."}
        </h2>
        <div
          className="la-model-tabs"
          role="tablist"
          aria-label="Model source"
          onKeyDown={(event) => {
            if (
              ["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)
            ) {
              event.preventDefault();
              const tab =
                event.key === "Home"
                  ? "local"
                  : event.key === "End"
                    ? "hub"
                    : modelDialogTab === "local"
                      ? "hub"
                      : "local";
              setModelDialogTab(tab);
            }
          }}
        >
          <button
            role="tab"
            id="local-model-tab"
            tabIndex={modelDialogTab === "local" ? 0 : -1}
            aria-selected={modelDialogTab === "local"}
            aria-controls="local-model-panel"
            onClick={() => setModelDialogTab("local")}
          >
            This computer
          </button>
          <button
            role="tab"
            id="hub-model-tab"
            tabIndex={modelDialogTab === "hub" ? 0 : -1}
            aria-selected={modelDialogTab === "hub"}
            aria-controls="hub-model-panel"
            onClick={() => setModelDialogTab("hub")}
          >
            Hugging Face
          </button>
        </div>
        <div
          role="tabpanel"
          id="hub-model-panel"
          aria-labelledby="hub-model-tab"
          hidden={modelDialogTab !== "hub"}
        >
          <HubBrowser
            active={modal && modelDialogTab === "hub"}
            onOpen={imported}
          />
        </div>
        <div
          role="tabpanel"
          id="local-model-panel"
          aria-labelledby="local-model-tab"
          hidden={modelDialogTab !== "local"}
        >
          <p>
            Choose a GGUF file for quantized inference, a Safetensors file for
            inspection, or a complete Transformers model folder for local text
            generation. A GGUF file includes its tokenizer. Folder loading needs
            config.json, local tokenizer files and Safetensors weights. Capture
            support varies by architecture.
          </p>
          <label>
            Path on this computer
            <input
              type="text"
              id="model-path"
              ref={pathField}
              placeholder="/path/to/model.gguf or /path/to/model-folder"
              autoComplete="off"
              value={path}
              onChange={(e) => setPath(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !importing) void openPath();
              }}
            />
          </label>
          <div className="la-row">
            <button
              className="la-button la-primary"
              id="import-path"
              disabled={importing}
              onClick={() => void openPath()}
            >
              Open local path
            </button>
            <button
              className="la-button"
              id="choose-files"
              onClick={() => files.current?.click()}
            >
              Choose files…
            </button>
            <button
              className="la-button"
              id="choose-folder"
              onClick={() => folder.current?.click()}
            >
              Choose folder…
            </button>
          </div>
          <input
            id="file-input"
            ref={files}
            type="file"
            accept=".gguf,.safetensors,.json,.txt,.model,.jinja,.tiktoken"
            multiple
            hidden
            onChange={(e) => {
              upload([...(e.target.files || [])]);
              e.target.value = "";
            }}
          />
          <input
            id="folder-input"
            ref={folder}
            type="file"
            webkitdirectory=""
            multiple
            hidden
            onChange={(e) => {
              upload([...(e.target.files || [])]);
              e.target.value = "";
            }}
          />
          <p className="la-small">
            A local path reads the original files. The file and folder pickers
            copy files into Dihedra’s local data directory.
          </p>
          <progress
            id="upload-progress"
            max={100}
            value={progress || 0}
            hidden={progress === null}
          />
          <div className="la-status" id="import-status" role="status">
            {status}
          </div>
          <ErrorMessage id="import-error">{error}</ErrorMessage>
          <div className="la-upload">
            <strong>Need a starting model?</strong>
            <p className="la-small">
              Download the official Qwen2.5-0.5B-Instruct checkpoint from
              Hugging Face: approximately 1 GB of weights plus tokenizer files.
            </p>
            <button
              className="la-button"
              id="download-qwen"
              disabled={downloading}
              onClick={() => void startDownload("safetensors")}
            >
              Download Qwen 0.5B
            </button>
            <button
              className="la-button"
              id="download-qwen-gguf"
              disabled={downloading}
              style={{ marginTop: 8 }}
              onClick={() => void startDownload("gguf")}
            >
              Download Qwen Q4_K_M · ~0.5 GB
            </button>
            <div className="la-status" id="download-status" role="status">
              {downloadText}
            </div>
          </div>
          <div className="la-eyebrow">Previously opened models</div>
          <div className="la-library" id="library">
            {models.length ? (
              models.map((model) => (
                <button
                  key={model.id}
                  className="la-button la-full"
                  onClick={() => {
                    void chooseModel(model.id)
                      .then(() => setModal(false))
                      .catch((error) => setError(message(error)));
                  }}
                >
                  <strong>{model.name}</strong>
                  <span className="la-small la-muted">
                    {n(model.tensor_count)} tensors ·{" "}
                    {model.inference_ready
                      ? "Inference ready"
                      : "Inspection only"}
                  </span>
                </button>
              ))
            ) : (
              <p className="la-small la-muted">
                Your library is empty. Open a file or folder above.
              </p>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
