export type View =
  | "explore"
  | "playground"
  | "lens"
  | "drift"
  | "attention"
  | "compare"
  | "query";
export type Device = "auto" | "cpu" | "metal" | "mps" | "cuda";
export interface Model {
  id: string;
  name: string;
  format: "gguf" | "safetensors";
  family: string;
  profile?: ModelProfileData;
  directory: string;
  gguf_file?: string;
  parameters: number;
  tensor_count: number;
  storage_bytes: number;
  layers: number[];
  dtypes: string[];
  quantization?: string;
  has_chat_template: boolean;
  capabilities: {
    attention: boolean;
    activations: boolean;
    lens: boolean;
    /** Capture is tested for this architecture, so it is on by default. */
    verified: boolean;
    attention_reason: string;
    activations_reason: string;
    lens_reason: string;
  };
  inference_ready: boolean;
  inference_reasons: string[];
  config: {
    hidden_size?: number;
    num_attention_heads?: number;
    num_key_value_heads?: number;
    [key: string]: unknown;
  };
}
export interface Tensor {
  id: string;
  model_id: string;
  name: string;
  canonical_name?: string;
  shape: number[];
  numel: number;
  dtype: string;
  component: string;
  layer: number | null;
  rows: number;
  cols: number;
  quantized?: boolean;
}
export interface QuantFormat {
  id: string;
  block: number;
  bits_per_weight: number;
  levels: number | null;
  shared_minimum: boolean;
  how: string;
}
export interface QuantBlock {
  row: number;
  start: number;
  length: number;
  selected: number;
  values: number[];
  restored: number[];
  scale: number | null;
  minimum: number | null;
  grid: number[] | null;
  codes: number[] | null;
}
export interface QuantPreview {
  format: QuantFormat;
  scope: string;
  requantized: boolean;
  elements: number;
  stored_bits_per_weight: number | null;
  applies: boolean;
  reason: string | null;
  note: string | null;
  bytes?: number;
  error?: {
    rms: number;
    mean_abs: number;
    max_abs: number;
    relative: number | null;
    signal_to_noise_db: number | null;
    changed: number;
  };
  histogram?: { limit: number; counts: number[] };
  worst_block?: { row: number; col: number };
  block?: QuantBlock;
}
export interface QuantizeTarget {
  id: string;
  bits_per_weight: number;
  about: string;
  estimated_bytes: number;
  needs: HubNeeds;
  fit: HubFit;
  same: boolean;
}
export interface QuantizeOptions {
  available: boolean;
  reason: string | null;
  targets: QuantizeTarget[];
  source?: { quantization: string; bytes: number; full_precision: boolean };
  note?: string | null;
  disk_free_bytes?: number | null;
  tool?: string;
}
export interface QuantizeJob {
  id: string;
  model_id: string;
  source_name: string;
  target: string;
  status: "running" | "cancelling" | "completed" | "failed" | "cancelled";
  estimated_bytes: number;
  written_bytes: number;
  error: string | null;
  result_model_id: string | null;
}
export interface TensorPage {
  items: Tensor[];
  total: number;
  elements: number;
}
export interface Region {
  row: number;
  col: number;
  r0: number;
  c0: number;
  prefix: number[];
}
export type Matrix = (number | null)[][];
export interface Tile {
  tensor_id: string;
  row: number;
  col: number;
  rows: number;
  cols: number;
  values: Matrix;
  scale: number;
  histogram: number[];
  provenance: string;
  stats: {
    mean: number | null;
    std: number | null;
    count: number;
    finite: number;
  };
}
export interface Scalar {
  value: number | null;
  display: string;
  dtype: string;
  indices: number[];
  stored_bytes_little_endian: string | null;
  quantization_block?: {
    block_index: number;
    index_in_block: number;
    elements_per_block: number;
    block_bytes_hex: string;
  };
}
export interface Analysis {
  provenance: string;
  scope: string;
  finite: number;
  elements: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  top_abs: { row: number; col: number; value: number }[];
}
export interface Comparison {
  a: Tile;
  b: Tile;
  delta: Matrix;
  mean_abs_delta: number | null;
  max_abs_delta: number | null;
  count: number;
}
export interface Hardware {
  backend: string;
  name: string;
  description?: string;
  buffer?: string;
}
export interface Runtime {
  generation: {
    context_length: number;
    max_new_tokens: number;
    attention_context_length: number;
    attention_max_bytes: number;
  };
  gguf: {
    devices: string[];
    metal: { available: boolean; description?: string; reason?: string };
  };
}
export interface Manifest {
  device: string;
  dtype: string;
  hardware?: Hardware;
  fallback_reason?: string | null;
  [key: string]: unknown;
}
export interface Metrics {
  output_tokens: number;
  tokens_per_second: number;
  generation_seconds: number;
  first_token_seconds: number | null;
}
export interface Run {
  id: string;
  model_id: string;
  model_name: string;
  prompt: string;
  created_at: number;
  status: string;
  response?: string;
  error?: string;
  manifest?: Manifest;
  metrics?: Metrics;
  settings: Generation;
  finish_reason?: string;
}
export interface Generation {
  attention_context_length?: number;
  attention_max_bytes?: number;
  context_length?: number;
  prompt: string;
  temperature: number;
  top_p: number;
  max_new_tokens: number;
  seed: number;
  device: Device;
  chat: boolean;
  trace_layers: number[];
  capture_attention: boolean;
  /** Absent on runs saved before the logit lens existed. */
  capture_lens?: boolean;
  /** A quantization lab format, or absent when no copy was compared. */
  compare_quantized?: string | null;
}
export interface Candidate {
  id: number;
  text: string;
  probability: number;
}
/** One block's output read as a next-token prediction (logit lens). */
export interface LensRow {
  layer: number;
  top: Candidate[];
  /** Probability and rank this block gives the token that was actually produced. */
  probability: number;
  rank: number;
}
export interface TokenEvent {
  type: "token";
  seq: number;
  run_id: string;
  position: number;
  token_id: number;
  token: string;
  response: string;
  phase: string;
  context_position: number;
  candidates: Candidate[];
  other_probability: number;
  activations: { layer: number; rms: number; mean: number }[];
  lens?: LensRow[];
}
export interface DriftToken {
  position: number;
  id: number;
  text: string;
  original: DriftReading;
  quantized: DriftReading;
  agrees: boolean;
  divergence_bits: number;
  drift: number[];
  lens:
    | {
        layer: number;
        original: { id: number; text: string };
        quantized: { id: number; text: string };
        same: boolean;
      }[]
    | null;
}
export interface DriftReading {
  top: { id: number; text: string };
  top_probability: number;
  probability: number;
}
export interface DriftEvent {
  type: "drift";
  seq: number;
  run_id: string;
  quantization: {
    format: string;
    tensors_quantized: number;
    tensors_kept: number;
    weights_quantized: number;
    weights: number;
    bits_per_weight: number;
    stored_bits_per_weight: number;
  };
  blocks: number;
  tokens: DriftToken[];
  agreement: number;
  mean_divergence_bits: number;
  max_divergence_bits: number;
  drift_by_block: number[];
  lens_available: boolean;
  lens_reason: string | null;
  method: string;
}
export type RunEvent =
  | TokenEvent
  | DriftEvent
  | {
      type: "status";
      seq: number;
      run_id: string;
      status: string;
      message: string;
    }
  | {
      type: "started";
      seq: number;
      run_id: string;
      manifest: Manifest;
      prompt_tokens: number;
    }
  | { type: "attention"; seq: number; run_id: string }
  | {
      type: "completed" | "cancelled" | "failed" | "interrupted";
      seq: number;
      run_id: string;
      message?: string;
      response?: string;
      metrics?: Metrics;
      finish_reason?: string;
    };
export interface AttentionToken {
  id: number;
  position: number;
  text: string;
}
export interface AttentionFrame {
  step: number;
  phase: string;
  query_positions: number[];
  keys: number;
}
export interface AttentionManifest {
  source?: string;
  layers: number[];
  heads: number;
  frames: AttentionFrame[];
  tokens: AttentionToken[];
  reason?: string;
  uncompressed_bytes?: number;
}
export interface AttentionMatrix {
  step: number;
  layer: number;
  head: number;
  phase: string;
  source: string;
  query_positions: number[];
  tokens: AttentionToken[];
  values: number[][];
  rows: number;
  cols: number;
  execution_device?: Hardware;
}
export type Download = {
  status: "idle" | "downloading" | "completed" | "failed";
  started_at?: number;
  model_id?: string;
  error?: string;
};

/** What a checkpoint needs from any machine, at the precision it is stored in. */
export interface HubNeeds {
  download_bytes: number | null;
  memory_bytes: number;
  /** Set when Dihedra would load the checkpoint itself: 16-bit on an NVIDIA GPU. */
  gpu_memory_bytes?: number | null;
  recommended_memory_bytes: number | null;
  basis: "files" | "parameters" | "estimate";
}
/** How a checkpoint measures up on the machine Dihedra is running on. */
export interface HubFit {
  verdict: "fits" | "tight" | "too_large" | "no_space" | "unknown";
  memory_bytes: number | null;
  device: "cpu" | "metal" | "cuda" | null;
  precision: "stored" | "float32" | "float16";
}
export interface HubMachine {
  system: string;
  arch: string;
  processor: string;
  memory_bytes: number | null;
  accelerator: {
    kind: "metal" | "cuda";
    name: string;
    memory_bytes: number | null;
    shared: boolean;
  } | null;
  disk_free_bytes: number | null;
}
export interface HubCard {
  repo_id: string;
  downloads: number;
  likes: number;
  gated: boolean;
  task: string | null;
  library?: string | null;
  license: string | string[] | null;
  formats: string[];
  parameters?: number | null;
  needs?: HubNeeds | null;
  fit?: HubFit | null;
}
export interface HubVariant {
  id: string;
  label: string;
  format: "gguf" | "safetensors";
  size: number;
  /** Its files could be identified. Nothing else stops a download but disk space. */
  downloadable: boolean;
  problems: string[];
  /** Whether the installed runtime can generate with it; null when only loading it can tell. */
  can_generate: boolean | null;
  notes: string[];
  family: string | null;
  attention: boolean | null;
  check: "config" | "runtime";
  profile?: ModelProfileData;
  needs?: HubNeeds;
  fit?: HubFit;
}
export interface HubAccessory {
  name: string;
  size: number;
  kind: string;
}
export interface HubModel extends HubCard {
  machine?: HubMachine;
  /** GGUF files that are not language models on their own, such as vision projectors. */
  accessories?: HubAccessory[];
  profile?: ModelProfileData;
  revision: string;
  url: string;
  variants: HubVariant[];
}
export interface HubJob {
  id: string;
  repo_id: string;
  revision: string;
  variant_id: string;
  format: string;
  status: string;
  error: string | null;
  model_id: string | null;
  path?: string;
  downloaded_bytes: number;
  total_bytes: number;
  files_done: number;
  files_total: number;
  current_file: string | null;
}

export type ProfileBasis =
  "checkpoint" | "publisher" | "inferred" | "unknown" | "conflict";
export interface ProfileEvidence {
  source: string;
  field: string;
  value: string;
  kind: "checkpoint" | "publisher" | "inferred";
  url?: string;
}
export interface ProfileFact {
  value: string | null;
  label: string;
  summary: string;
  basis: ProfileBasis;
  evidence: ProfileEvidence[];
}
export interface ModelProfileData {
  version: number;
  architecture: ProfileFact;
  structure: ProfileFact;
  reasoning: ProfileFact;
  notes: string[];
  provenance: { repo_id?: string; revision?: string };
}
