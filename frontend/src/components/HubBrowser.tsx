import { useEffect, useRef, useState } from "react";
import {
  ArrowDownToLine,
  ArrowUpRight,
  Box,
  Check,
  HardDrive,
  Search,
} from "lucide-react";
import { api, message, terminal } from "../api";
import { useDihedra } from "../workspace";
import type { HubCard, HubJob, HubMachine, HubModel, Model } from "../types";
import { ErrorMessage } from "./common";
import {
  FitBadge,
  MachineNeeds,
  TASKS,
  bytes,
  machineSummary,
  taskLabel,
} from "./MachineFit";
import { ModelProfile } from "./ModelProfile";

const counts = (value: number) =>
  new Intl.NumberFormat("en", { notation: "compact" }).format(value);
const finished = (job: HubJob) => terminal(job.status);
const jobLabel: Record<string, string> = {
  queued: "Preparing download",
  downloading: "Downloading",
  verifying: "Verifying file checksum",
  indexing: "Indexing tensors",
  completed: "Ready in your library",
  failed: "Download failed",
  cancelled: "Download cancelled",
  interrupted: "Download interrupted",
  cancelling: "Cancelling…",
};

export function HubBrowser({
  active,
  onOpen,
}: {
  active: boolean;
  onOpen: (model: Model) => Promise<void>;
}) {
  const { booted, refreshModels, notify } = useDihedra();
  const [query, setQuery] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [format, setFormat] = useState("all");
  const [task, setTask] = useState("all");
  const [machine, setMachine] = useState<HubMachine>();
  const [sort, setSort] = useState("downloads");
  const [offset, setOffset] = useState(0);
  const [revision, setRevision] = useState(0);
  const [results, setResults] = useState<HubCard[]>([]);
  const [next, setNext] = useState<number | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [repo, setRepo] = useState("");
  const [detail, setDetail] = useState<HubModel | null>(null);
  const [variantId, setVariantId] = useState("");
  const [detailsLoading, setDetailsLoading] = useState(false);
  const [detailError, setDetailError] = useState("");
  const [jobs, setJobs] = useState<HubJob[]>([]);
  const [jobError, setJobError] = useState("");
  const [starting, setStarting] = useState(false);
  const [opening, setOpening] = useState<string | null>(null);
  const [pollRevision, setPollRevision] = useState(0);
  const [revealDownload, setRevealDownload] = useState(0);
  const downloadShelf = useRef<HTMLElement>(null);
  const searchField = useRef<HTMLInputElement>(null);
  const detailPanel = useRef<HTMLElement>(null);
  const callbacks = useRef({ active, onOpen, refreshModels, notify });
  callbacks.current = { active, onOpen, refreshModels, notify };
  const autoOpen = useRef(new Set<string>());
  const previous = useRef(new Map<string, string>());
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  useEffect(() => {
    if (active) searchField.current?.focus();
  }, [active]);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    setSearching(true);
    setSearchError("");
    const params = new URLSearchParams({
      q: submitted,
      format,
      task,
      sort,
      offset: String(offset),
    });
    void api<{
      items: HubCard[];
      next_offset: number | null;
      machine?: HubMachine;
    }>(`/hub/search?${params}`, undefined, controller.signal)
      .then((value) => {
        setResults(value.items);
        setNext(value.next_offset);
        if (value.machine) setMachine(value.machine);
      })
      .catch((error) => {
        if (!controller.signal.aborted) setSearchError(message(error));
      })
      .finally(() => {
        if (!controller.signal.aborted) setSearching(false);
      });
    return () => controller.abort();
  }, [active, submitted, format, task, sort, offset, revision]);

  useEffect(() => {
    if (!repo || !active) return;
    const controller = new AbortController();
    setDetailsLoading(true);
    setDetail(null);
    setDetailError("");
    void api<HubModel>(
      `/hub/model?${new URLSearchParams({ repo_id: repo })}`,
      undefined,
      controller.signal,
    )
      .then((value) => {
        setDetail(value);
        if (value.machine) setMachine(value.machine);
        if (window.matchMedia("(max-width: 736px)").matches)
          detailPanel.current?.scrollIntoView({ block: "start" });
        const ready = value.variants.filter((v) => v.downloadable);
        setVariantId(
          (
            ready.find((v) => /q4_k_m/i.test(v.id)) ||
            ready[0] ||
            value.variants[0]
          )?.id || "",
        );
      })
      .catch((error) => {
        if (!controller.signal.aborted) setDetailError(message(error));
      })
      .finally(() => {
        if (!controller.signal.aborted) setDetailsLoading(false);
      });
    return () => controller.abort();
  }, [repo, active, revision]);

  const openJob = async (job: HubJob) => {
    setOpening(job.id);
    setJobError("");
    try {
      const models = await callbacks.current.refreshModels();
      const model = models.find((m) => m.id === job.model_id);
      if (!model)
        throw Error(
          "Model files are no longer in the library. Resume the download to restore them.",
        );
      await callbacks.current.onOpen(model);
    } catch (error) {
      if (alive.current) setJobError(message(error));
    } finally {
      if (alive.current) setOpening(null);
    }
  };
  const openJobRef = useRef(openJob);
  openJobRef.current = openJob;

  useEffect(() => {
    if (!booted) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const controller = new AbortController();
    const poll = async () => {
      try {
        const values = await api<HubJob[]>(
          "/hub/downloads",
          undefined,
          controller.signal,
        );
        if (stopped) return;
        setJobs(values);
        for (const job of values) {
          const before = previous.current.get(job.id);
          previous.current.set(job.id, job.status);
          if (
            job.status === "completed" &&
            ((before && before !== "completed") || autoOpen.current.has(job.id))
          ) {
            await callbacks.current.refreshModels();
            if (autoOpen.current.delete(job.id) && callbacks.current.active)
              void openJobRef.current(job);
            else
              callbacks.current.notify(
                `${job.repo_id} is ready. Open it from Browse models or your local library.`,
              );
          }
        }
        if (values.some((j) => !finished(j)) || callbacks.current.active)
          timer = setTimeout(
            () => void poll(),
            values.some((j) => !finished(j)) ? 800 : 4000,
          );
      } catch (error) {
        if (!stopped) {
          setJobError(message(error));
          timer = setTimeout(() => void poll(), 4000);
        }
      }
    };
    void poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
      controller.abort();
    };
  }, [booted, pollRevision, active]);

  useEffect(() => {
    if (revealDownload && callbacks.current.active)
      (
        downloadShelf.current?.querySelector('[data-active="true"]') ||
        downloadShelf.current
      )?.scrollIntoView({ block: "nearest" });
  }, [revealDownload]);
  useEffect(() => {
    if (jobError && callbacks.current.active)
      document
        .getElementById("hub-job-error")
        ?.scrollIntoView({ block: "nearest" });
  }, [jobError]);

  const download = async () => {
    if (!detail || !variantId) return;
    setStarting(true);
    setJobError("");
    try {
      const job = await api<HubJob>("/hub/downloads", {
        repo_id: detail.repo_id,
        revision: detail.revision,
        variant_id: variantId,
      });
      if (!alive.current) return;
      setJobs((values) => [job, ...values.filter((v) => v.id !== job.id)]);
      if (job.status === "completed") await openJob(job);
      else {
        autoOpen.current.add(job.id);
        setRevealDownload((v) => v + 1);
      }
      setPollRevision((v) => v + 1);
    } catch (error) {
      if (alive.current) setJobError(message(error));
    } finally {
      if (alive.current) setStarting(false);
    }
  };
  const action = async (job: HubJob, operation: "retry" | "cancel") => {
    setJobError("");
    try {
      const value = await api<HubJob>(
        `/hub/downloads/${job.id}/${operation}`,
        {},
      );
      setJobs((values) => values.map((j) => (j.id === value.id ? value : j)));
      autoOpen.current.delete(job.id);
      setPollRevision((v) => v + 1);
    } catch (error) {
      setJobError(message(error));
    }
  };
  const variant = detail?.variants.find((v) => v.id === variantId);
  const busy = starting || jobs.some((j) => !finished(j));
  const matchingActiveJob =
    detail &&
    jobs.find(
      (j) =>
        j.repo_id === detail.repo_id &&
        j.revision === detail.revision &&
        j.variant_id === variantId &&
        !finished(j),
    );
  const selectedJob =
    detail &&
    jobs.find(
      (j) =>
        j.repo_id === detail.repo_id &&
        j.revision === detail.revision &&
        j.variant_id === variantId &&
        j.status === "completed",
    );
  return (
    <div className="la-hub">
      <form
        className="la-hub-search"
        onSubmit={(event) => {
          event.preventDefault();
          setSubmitted(query.trim());
          setOffset(0);
          setRevision((v) => v + 1);
        }}
      >
        <label className="la-hub-searchfield">
          <span className="la-sr-only">Search Hugging Face models</span>
          <Search aria-hidden="true" />
          <input
            id="hub-search"
            ref={searchField}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search models or paste an owner/model ID"
            autoComplete="off"
          />
        </label>
        <button className="la-button la-primary" type="submit">
          Search
        </button>
      </form>
      <div className="la-hub-filters">
        <label>
          Format{" "}
          <select
            aria-label="Hub model format"
            value={format}
            onChange={(event) => {
              setFormat(event.target.value);
              setOffset(0);
            }}
          >
            <option value="all">All formats</option>
            <option value="gguf">GGUF · quantized</option>
            <option value="safetensors">Safetensors</option>
          </select>
        </label>
        <label>
          Task{" "}
          <select
            aria-label="Hub task"
            value={task}
            onChange={(event) => {
              setTask(event.target.value);
              setOffset(0);
            }}
          >
            {TASKS.map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Sort{" "}
          <select
            aria-label="Hub sort"
            value={sort}
            onChange={(event) => {
              setSort(event.target.value);
              setOffset(0);
            }}
          >
            <option value="downloads">Most downloaded</option>
            <option value="lastModified">Recently updated</option>
          </select>
        </label>
        <span className="la-small la-muted" id="hub-machine">
          {machine ? `This machine: ${machineSummary(machine)}` : ""}
        </span>
      </div>
      <div className="la-hub-columns">
        <section
          className="la-hub-results"
          aria-label="Model search results"
          aria-busy={searching}
        >
          <div className="la-hub-sectionhead">
            <span className="la-eyebrow">
              {submitted ? "Search results" : "Discover models"}
            </span>
            <span className="la-small la-muted" role="status">
              {searching
                ? "Searching…"
                : `${results.length} ${results.length === 1 ? "result" : "results"}`}
            </span>
          </div>
          <ErrorMessage id="hub-search-error">{searchError}</ErrorMessage>
          {!searching && !searchError && !results.length && (
            <div className="la-hub-empty">
              <Search aria-hidden="true" />
              <h3>No matching models</h3>
              <p>
                Try a model family, another format, or an exact owner/model ID.
              </p>
            </div>
          )}
          {results.map((card) => (
            <button
              key={card.repo_id}
              className="la-hub-card"
              aria-pressed={repo === card.repo_id}
              onClick={() => setRepo(card.repo_id)}
            >
              <span className="la-hub-cardicon">
                <Box aria-hidden="true" />
              </span>
              <span className="la-hub-cardbody">
                <small>
                  {card.repo_id.includes("/")
                    ? card.repo_id.split("/")[0]
                    : "Hugging Face"}
                </small>
                <strong>{card.repo_id.split("/").at(-1)}</strong>
                <span className="la-hub-cardmeta">
                  {card.fit && <FitBadge fit={card.fit} compact />}
                  {card.task && (
                    <span className="la-tag">{taskLabel(card.task)}</span>
                  )}
                  {card.formats.map((f) => (
                    <span className="la-tag" key={f}>
                      {f === "gguf" ? "GGUF" : "Safetensors"}
                    </span>
                  ))}
                  {card.gated && <span className="la-tag">Gated</span>}
                  {card.parameters ? (
                    <span>{counts(card.parameters)} params</span>
                  ) : null}
                  <span>
                    <ArrowDownToLine aria-hidden="true" />{" "}
                    {counts(card.downloads)}
                  </span>
                  <span>♡ {counts(card.likes)}</span>
                </span>
              </span>
            </button>
          ))}
          <div className="la-hub-pagination">
            <button
              className="la-button la-quiet"
              disabled={offset === 0 || searching}
              onClick={() => setOffset(Math.max(0, offset - 12))}
            >
              ← Previous
            </button>
            <span className="la-small la-muted">
              Page {Math.floor(offset / 12) + 1}
            </span>
            <button
              className="la-button la-quiet"
              disabled={next === null || searching}
              onClick={() => next !== null && setOffset(next)}
            >
              Next →
            </button>
          </div>
        </section>
        <section
          className="la-hub-detail"
          ref={detailPanel}
          aria-label="Selected model"
          aria-busy={detailsLoading}
        >
          {detailsLoading ? (
            <div className="la-hub-empty" role="status">
              <Box className="la-hub-pulse" aria-hidden="true" />
              <h3>Inspecting checkpoint…</h3>
              <p>Checking files, architecture, and download size.</p>
            </div>
          ) : detailError ? (
            <>
              <ErrorMessage id="hub-detail-error">{detailError}</ErrorMessage>
              <button
                className="la-button"
                onClick={() => setRevision((v) => v + 1)}
              >
                Retry model details
              </button>
            </>
          ) : detail ? (
            <>
              <div className="la-hub-sectionhead">
                <span className="la-eyebrow">Checkpoint details</span>
                <a
                  href={detail.url}
                  target="_blank"
                  rel="noreferrer"
                  className="la-hub-link"
                >
                  Model card <ArrowUpRight aria-hidden="true" />
                </a>
              </div>
              <h3 className="la-hub-name">
                {detail.repo_id.split("/").at(-1)}
              </h3>
              <p className="la-small la-muted">
                by {detail.repo_id.split("/")[0]}
              </p>
              <div className="la-hub-tags">
                {detail.task && (
                  <span className="la-tag">{taskLabel(detail.task)}</span>
                )}
                {detail.license && (
                  <span className="la-tag">
                    {Array.isArray(detail.license)
                      ? detail.license.join(", ")
                      : detail.license}
                  </span>
                )}
                <span className="la-tag">
                  Revision {detail.revision.slice(0, 7)}
                </span>
              </div>
              {detail.gated && (
                <p className="la-hub-note">
                  This model is gated. Accept its terms on the model card and
                  sign in on this computer with{" "}
                  <code>.venv/bin/hf auth login</code> or restart with{" "}
                  <code>HF_TOKEN</code>.
                </p>
              )}
              {detail.variants.length ? (
                <>
                  <label className="la-hub-variant">
                    Checkpoint / quantization
                    <select
                      id="hub-variant"
                      value={variantId}
                      onChange={(event) => setVariantId(event.target.value)}
                    >
                      {detail.variants.map((v) => (
                        <option key={v.id} value={v.id}>
                          {v.label}
                          {v.downloadable ? "" : " · incomplete"}
                        </option>
                      ))}
                    </select>
                  </label>
                  {variant && (
                    <>
                      <div className="la-hub-size">
                        <HardDrive aria-hidden="true" />
                        <strong>{bytes(variant.size)}</strong>
                        <span>download size</span>
                      </div>
                      {variant.needs && (
                        <MachineNeeds
                          needs={variant.needs}
                          fit={variant.fit}
                          machine={machine}
                        />
                      )}
                      <ModelProfile
                        id="hub-model-profile"
                        compact
                        profile={variant.profile || detail.profile}
                      />
                      <div className="la-hub-capabilities">
                        <div>
                          <span
                            className={`la-hub-indicator ${variant.can_generate === false || !variant.downloadable ? "la-hub-secondary" : ""}`}
                          />
                          <strong id="hub-generation">
                            {!variant.downloadable
                              ? "Files could not be identified"
                              : variant.can_generate === null
                                ? "GGUF · llama.cpp checks it when it loads"
                                : variant.can_generate
                                  ? "Generates with the installed runtime"
                                  : "Opens for exploring its weights"}
                          </strong>
                        </div>
                        <p id="hub-generation-note">
                          {!variant.downloadable
                            ? variant.problems.join(" ")
                            : variant.can_generate === null
                              ? `${variant.family ? `${variant.family} · ` : ""}The installed llama.cpp runtime checks the architecture and tokenizer on the first run.`
                              : variant.can_generate
                                ? `${variant.family} · built-in Transformers loader. Final validation happens locally after download.`
                                : `You can download it and inspect every tensor. Generation is not available: ${variant.notes.join(" ")}`}
                        </p>
                        {variant.can_generate !== false &&
                          variant.downloadable && (
                            <>
                              <div>
                                <span className="la-hub-indicator la-hub-secondary" />
                                <strong>
                                  Attention capture:{" "}
                                  {variant.attention === null
                                    ? "checked after download"
                                    : variant.attention
                                      ? "tested for this architecture"
                                      : variant.format === "gguf"
                                        ? "not available for this architecture yet"
                                        : "available to try, untested"}
                                </strong>
                              </div>
                              <p>
                                {variant.format === "gguf"
                                  ? "Native capture covers Qwen2, Qwen3, and Llama GGUF files."
                                  : variant.attention
                                    ? "Capture is independent of generation and subject to your run’s token and memory budgets."
                                    : "Capture is off by default here. Dihedra checks what it captures and stops the run if the values are wrong."}
                              </p>
                            </>
                          )}
                      </div>
                      {!!detail.accessories?.length && (
                        <p
                          className="la-small la-muted la-hub-footnote"
                          id="hub-accessories"
                        >
                          Also in this repository:{" "}
                          {detail.accessories
                            .slice(0, 4)
                            .map(
                              (file) =>
                                `${file.name} (${file.kind}, ${bytes(file.size)})`,
                            )
                            .join(", ")}
                          {detail.accessories.length > 4
                            ? ` and ${detail.accessories.length - 4} more`
                            : ""}
                          . These are not language models on their own, so they
                          are not offered as checkpoints.
                        </p>
                      )}
                      <button
                        id="hub-download"
                        className="la-button la-primary la-full"
                        disabled={
                          !variant.downloadable ||
                          (!selectedJob && busy) ||
                          opening !== null
                        }
                        onClick={() =>
                          void (selectedJob ? openJob(selectedJob) : download())
                        }
                      >
                        {selectedJob ? (
                          <>
                            <Check aria-hidden="true" /> Open downloaded model
                          </>
                        ) : (
                          <>
                            <ArrowDownToLine aria-hidden="true" />{" "}
                            {starting
                              ? "Preparing…"
                              : matchingActiveJob
                                ? jobLabel[matchingActiveJob.status] ||
                                  "Download in progress"
                                : busy
                                  ? "Another download is running"
                                  : "Download & open"}
                          </>
                        )}
                      </button>
                      <p className="la-small la-muted la-hub-footnote">
                        Weights stay on this computer. Memory figures are
                        estimates from the size of the weights.
                      </p>
                    </>
                  )}
                </>
              ) : (
                <>
                  {detail.needs && (
                    <MachineNeeds
                      needs={detail.needs}
                      fit={detail.fit}
                      machine={machine}
                    />
                  )}
                  <p className="la-hub-note">
                    This repository has no GGUF or Safetensors files, the two
                    weight formats Dihedra reads, so there is nothing here it
                    can download.
                  </p>
                  <ModelProfile
                    id="hub-model-profile"
                    compact
                    profile={detail.profile}
                  />
                </>
              )}
            </>
          ) : (
            <div className="la-hub-empty">
              <Box aria-hidden="true" />
              <h3>Find your next model.</h3>
              <p>
                Select a result to see its formats, download size, the machine
                it needs and whether it fits this one.
              </p>
              <span className="la-tag">Real weights. Local inference.</span>
            </div>
          )}
        </section>
      </div>
      <ErrorMessage id="hub-job-error">{jobError}</ErrorMessage>
      {jobs.length > 0 && (
        <section
          ref={downloadShelf}
          className="la-hub-downloads"
          aria-label="Model downloads"
        >
          <div className="la-hub-sectionhead">
            <span className="la-eyebrow">Downloads</span>
            <span className="la-small la-muted">
              Resume partial downloads, even after a restart
            </span>
          </div>
          {jobs.map((job) => (
            <article
              key={job.id}
              className="la-hub-job"
              data-job={job.id}
              data-active={!finished(job)}
            >
              <div className="la-hub-jobhead">
                <div>
                  <strong>{job.repo_id}</strong>
                  <p className="la-small la-muted">
                    {job.variant_id === "safetensors"
                      ? "Safetensors checkpoint"
                      : job.variant_id}
                  </p>
                </div>
                <span className="la-tag" role="status">
                  {jobLabel[job.status] || job.status}
                </span>
              </div>
              {!finished(job) && (
                <progress
                  aria-label={`Download progress for ${job.repo_id}`}
                  max={Math.max(1, job.total_bytes)}
                  value={job.downloaded_bytes}
                />
              )}
              <div className="la-hub-jobfoot">
                <span className="la-small la-muted">
                  {bytes(job.downloaded_bytes)} / {bytes(job.total_bytes)} ·{" "}
                  {job.files_done}/{job.files_total} files
                  {!finished(job) &&
                    job.total_bytes > 0 &&
                    ` · ${Math.floor((job.downloaded_bytes / job.total_bytes) * 100)}%`}
                </span>
                <div>
                  {job.status === "completed" ? (
                    <button
                      className="la-button la-quiet"
                      disabled={opening !== null}
                      onClick={() => void openJob(job)}
                    >
                      {opening === job.id ? "Opening…" : "Open model →"}
                    </button>
                  ) : finished(job) ? (
                    <button
                      className="la-button la-quiet"
                      disabled={busy}
                      onClick={() => void action(job, "retry")}
                    >
                      Resume download
                    </button>
                  ) : (
                    <button
                      className="la-button la-quiet"
                      disabled={job.status === "cancelling"}
                      onClick={() => void action(job, "cancel")}
                    >
                      Cancel download
                    </button>
                  )}
                </div>
              </div>
              {job.current_file && !finished(job) && (
                <p className="la-small la-muted la-hub-filename">
                  {job.current_file}
                </p>
              )}
              {job.error && <p className="la-hub-note">{job.error}</p>}
              {job.path && (
                <p className="la-small la-muted la-hub-filename">{job.path}</p>
              )}
            </article>
          ))}
        </section>
      )}
    </div>
  );
}
