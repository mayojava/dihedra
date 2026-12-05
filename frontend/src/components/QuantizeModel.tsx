import { useEffect, useState } from "react";
import { api, message } from "../api";
import type { Model, QuantizeJob, QuantizeOptions } from "../types";
import { useDihedra } from "../workspace";
import { ErrorMessage } from "./common";
import { FitBadge, bytes } from "./MachineFit";

const running = (job: QuantizeJob | null) =>
  job?.status === "running" || job?.status === "cancelling";

/** Make a smaller GGUF of the open model with llama.cpp, and add it to the library. */
export function QuantizeModel({ model }: { model: Model }) {
  const { refreshModels, chooseModel } = useDihedra();
  const [options, setOptions] = useState<QuantizeOptions | null>(null),
    [target, setTarget] = useState("Q4_K_M");
  const [job, setJob] = useState<QuantizeJob | null>(null),
    [error, setError] = useState("");

  useEffect(() => {
    let current = true;
    setOptions(null);
    setError("");
    api<QuantizeOptions>(`/models/${model.id}/quantize`)
      .then((next) => current && setOptions(next))
      .catch((e) => current && setError(message(e)));
    api<QuantizeJob[]>("/quantize/jobs")
      .then((jobs) => current && setJob(jobs[0] ?? null))
      .catch(() => undefined);
    return () => {
      current = false;
    };
  }, [model.id]);

  // While llama.cpp works, follow the file it is writing.
  const active = running(job);
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(async () => {
      try {
        const [latest] = await api<QuantizeJob[]>("/quantize/jobs");
        setJob(latest ?? null);
        if (latest?.status === "completed") await refreshModels();
      } catch (e) {
        setError(message(e));
      }
    }, 700);
    return () => clearInterval(timer);
  }, [active]);

  const start = async () => {
    setError("");
    try {
      setJob(
        await api<QuantizeJob>(`/models/${model.id}/quantize`, { target }),
      );
    } catch (e) {
      setError(message(e));
    }
  };
  const stop = async () => {
    if (!job) return;
    try {
      setJob(await api<QuantizeJob>(`/quantize/jobs/${job.id}/cancel`, {}));
    } catch (e) {
      setError(message(e));
    }
  };

  const chosen = options?.targets.find((item) => item.id === target);
  const progress = job
    ? Math.min(1, job.written_bytes / Math.max(1, job.estimated_bytes))
    : 0;
  return (
    <section
      className="la-quant"
      id="quant-model"
      aria-label="Quantize the model"
    >
      <div className="la-quant-head">
        <div>
          <div className="la-eyebrow">Quantize the whole model</div>
          <h3>Make a smaller GGUF of {model.name}</h3>
          <p className="la-small la-muted">
            Runs on this machine and adds the result to your library. The
            original file is not changed.
            {options?.tool ? ` Done by ${options.tool}.` : ""}
          </p>
        </div>
      </div>
      <ErrorMessage id="quant-model-error">{error}</ErrorMessage>
      {options && !options.available && (
        <p className="la-note" id="quant-unavailable">
          {options.reason}
        </p>
      )}
      {options?.available && (
        <>
          {options.note && (
            <p className="la-note" id="quant-source-note">
              {options.note}
            </p>
          )}
          <div className="la-quant-table la-quant-targets">
            <table id="quant-targets">
              <thead>
                <tr>
                  <th>Format</th>
                  <th>Bits per weight</th>
                  <th>What it is</th>
                  <th>Expected size</th>
                  <th>On this machine</th>
                </tr>
              </thead>
              <tbody>
                {options.targets.map((item) => (
                  <tr
                    key={item.id}
                    data-selected={item.id === target || undefined}
                  >
                    <td>
                      <label>
                        <input
                          type="radio"
                          name="quant-target"
                          value={item.id}
                          checked={item.id === target}
                          disabled={active}
                          onChange={() => setTarget(item.id)}
                        />
                        {item.id}
                      </label>
                    </td>
                    <td>{Number(item.bits_per_weight.toFixed(2))}</td>
                    <td>
                      {item.about}
                      {item.same ? " This file is already in this format." : ""}
                    </td>
                    <td>about {bytes(item.estimated_bytes)}</td>
                    <td>
                      <FitBadge fit={item.fit} compact />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="la-quant-actions">
            <button
              className="la-button la-primary"
              id="quant-start"
              disabled={active || !chosen}
              onClick={start}
            >
              {active ? "Quantizing…" : `Quantize to ${target}`}
            </button>
            {chosen && !active && (
              <span className="la-small la-muted" id="quant-plan">
                {bytes(options.source!.bytes)} now, about{" "}
                {bytes(chosen.estimated_bytes)} after
                {options.disk_free_bytes != null
                  ? ` · ${bytes(options.disk_free_bytes)} free on this disk`
                  : ""}
              </span>
            )}
          </div>
        </>
      )}
      {job && (
        <div className="la-quant-job" id="quant-job" data-status={job.status}>
          {active ? (
            <>
              <progress id="quant-progress" value={progress} max={1} />
              <span id="quant-job-status">
                {job.status === "cancelling"
                  ? "Stopping…"
                  : `Writing ${job.target} of ${job.source_name}: ${bytes(job.written_bytes)} of about ${bytes(job.estimated_bytes)}`}
              </span>
              <button
                className="la-button"
                id="quant-stop"
                disabled={job.status === "cancelling"}
                onClick={stop}
              >
                Stop
              </button>
            </>
          ) : job.status === "completed" ? (
            <>
              <span id="quant-job-status">
                Made the {job.target} file of {job.source_name}:{" "}
                {bytes(job.written_bytes)}.
              </span>
              <button
                className="la-button"
                id="quant-open"
                onClick={() =>
                  job.result_model_id && chooseModel(job.result_model_id)
                }
              >
                Open it
              </button>
            </>
          ) : (
            <span id="quant-job-status">
              {job.status === "cancelled"
                ? `Stopped. No ${job.target} file was kept.`
                : job.error}
            </span>
          )}
        </div>
      )}
    </section>
  );
}
