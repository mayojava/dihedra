import {
  Check,
  CircleHelp,
  HardDrive,
  MemoryStick,
  TriangleAlert,
  X,
} from "lucide-react";
import type { HubFit, HubMachine, HubNeeds } from "../types";

const GIB = 1024 ** 3;
const round = (value: number) =>
  value.toLocaleString("en-US", { maximumFractionDigits: 1 });
export const bytes = (value: number) => {
  if (!value) return "0 B";
  const power = Math.min(4, Math.floor(Math.log(value) / Math.log(1024)));
  return `${(value / 1024 ** power).toLocaleString("en-US", { maximumFractionDigits: power ? 2 : 0 })} ${["B", "KiB", "MiB", "GiB", "TiB"][power]}`;
};
/** Memory the way machines are sold: 16 GB, 64 GB, 1.5 TB. */
export const memory = (value: number) => {
  const size = value / GIB;
  if (size >= 1024) return `${round(size / 1024)} TB`;
  if (size >= 10) return `${Math.round(size)} GB`;
  if (size >= 1) return `${round(size)} GB`;
  return `${Math.max(1, Math.round(size * 1024))} MB`;
};

/** Hub tasks offered as a filter. Every other task still shows under "All tasks". */
export const TASKS: [string, string][] = [
  ["all", "All tasks"],
  ["text-generation", "Text generation"],
  ["image-text-to-text", "Image + text to text"],
  ["any-to-any", "Any-to-any"],
  ["text-to-image", "Text to image"],
  ["text-to-video", "Text to video"],
  ["automatic-speech-recognition", "Speech recognition"],
  ["text-to-speech", "Text to speech"],
  ["feature-extraction", "Embeddings"],
];
const taskNames = new Map(TASKS);
export const taskLabel = (task: string) =>
  taskNames.get(task) ??
  task.replace(/-/g, " ").replace(/^./, (first) => first.toUpperCase());

export const machineSummary = (machine: HubMachine) =>
  [
    machine.processor,
    machine.memory_bytes && `${memory(machine.memory_bytes)} memory`,
    machine.accelerator?.kind === "cuda" &&
      `${machine.accelerator.name}${machine.accelerator.memory_bytes ? ` ${memory(machine.accelerator.memory_bytes)}` : ""}`,
    machine.disk_free_bytes !== null &&
      `${memory(machine.disk_free_bytes)} free disk`,
  ]
    .filter(Boolean)
    .join(" · ");

const verdicts = {
  fits: { label: "Fits this machine", short: "Fits", Icon: Check },
  tight: {
    label: "Tight on this machine",
    short: "Tight fit",
    Icon: TriangleAlert,
  },
  too_large: {
    label: "Too large for this machine",
    short: "Too large",
    Icon: X,
  },
  no_space: {
    label: "Not enough free disk",
    short: "No disk space",
    Icon: HardDrive,
  },
  unknown: { label: "Fit unknown", short: "Fit unknown", Icon: CircleHelp },
};

export function FitBadge({ fit, compact }: { fit: HubFit; compact?: boolean }) {
  const { label, short, Icon } = verdicts[fit.verdict];
  return (
    <span
      className="la-fit"
      data-verdict={fit.verdict}
      title={compact ? label : undefined}
    >
      <Icon aria-hidden="true" /> {compact ? short : label}
    </span>
  );
}

const suits = (needs: HubNeeds) => {
  const tier = needs.recommended_memory_bytes;
  // Dihedra loads Safetensors as 32-bit floats, or as 16-bit ones on an NVIDIA GPU.
  const gpu = needs.gpu_memory_bytes
    ? `, or an NVIDIA GPU with about ${memory(needs.gpu_memory_bytes)}`
    : "";
  if (tier === null)
    return `Beyond a single server: more than 4 TB of memory${gpu}.`;
  return tier >= 192 * GIB
    ? `Needs a server with ${memory(tier)} of memory or more${gpu}.`
    : `Suits machines with ${memory(tier)} of memory or more${gpu}.`;
};
const basis = {
  files: "",
  parameters: " Sized from the Hub's parameter count.",
  estimate: " Estimated for a 4-bit GGUF; choose a file for exact figures.",
};

const here = (fit: HubFit, needs: HubNeeds, machine?: HubMachine) => {
  if (fit.verdict === "unknown")
    return "This machine's memory could not be measured.";
  if (fit.verdict === "no_space")
    return `The download is ${bytes(needs.download_bytes || 0)}${
      machine?.disk_free_bytes != null
        ? `; this machine has ${bytes(machine.disk_free_bytes)} free`
        : ""
    }.`;
  const onGpu = fit.device === "cuda";
  const budget = onGpu
    ? machine?.accelerator?.memory_bytes
    : machine?.memory_bytes;
  return `Running it here takes about ${memory(fit.memory_bytes || 0)}${
    onGpu ? " on the NVIDIA GPU" : ""
  }.${
    budget
      ? ` This machine has ${memory(budget)} of ${onGpu ? "GPU " : ""}memory.`
      : ""
  }${fit.verdict === "tight" ? " Close other apps before running it." : ""}`;
};

/** What a checkpoint needs from any machine, and how this one measures up. */
export function MachineNeeds({
  needs,
  fit,
  machine,
}: {
  needs: HubNeeds;
  fit?: HubFit | null;
  machine?: HubMachine;
}) {
  return (
    <div className="la-hub-needs" id="hub-needs">
      <div className="la-hub-size">
        <MemoryStick aria-hidden="true" />
        <strong>≈ {memory(needs.memory_bytes)}</strong>
        <span>
          memory to run
          {needs.gpu_memory_bytes ? " as 32-bit floats" : ""}
        </span>
      </div>
      <p>
        {suits(needs)}
        {basis[needs.basis]}
      </p>
      {fit && (
        <>
          <FitBadge fit={fit} />
          <p>{here(fit, needs, machine)}</p>
        </>
      )}
    </div>
  );
}
