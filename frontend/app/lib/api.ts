export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL || "/api";

export async function responseError(response: Response): Promise<Error> {
  const body = await response.text();
  if (response.status === 502 && body === "Upstream unavailable") return new Error("Video services are temporarily unavailable. Try again shortly.");
  if (response.status === 401) return new Error("Sign in through Account access in the library to continue.");
  let message = body;
  try { const value = JSON.parse(body); if (typeof value.detail === "string") message = value.detail; } catch {}
  return new Error(message || `Request failed (${response.status}). Please try again.`);
}

export type StageName =
  | "stabilize"
  | "poststabilize"
  | "audio"
  | "transcribe"
  | "translate"
  | "tts"
  | "lipsync"
  | "mux";

export type StageStatus =
  | "pending"
  | "running"
  | "done"
  | "failed"
  | "skipped";

export type TtsBackend = "auto" | "xtts" | "cosyvoice3" | "moss";

export type LipsyncBackend = "none" | "wav2lip" | "musetalk" | "latentsync" | "tbdub";

export interface StageRecord {
  name: StageName;
  status: StageStatus;
  duration_ms: number | null;
  output: any;
  error: string | null;
  progress: number | null;
  eta_seconds: number | null;
}

export interface JobRecord {
  job_id: string;
  mode?: string | null;
  status: "queued" | "running" | "completed" | "failed" | "cancelling" | "cancelled";
  current_stage: StageName | null;
  target_language: string;
  source_language: string | null;
  tts_backend?: string | null;
  lipsync_backend: LipsyncBackend | null;
  lipsync_quality?: Record<string, unknown> | null;
  source_duration_seconds: number | null;
  input_filename: string;
  created_at: string;
  completed_at: string | null;
  error: string | null;
  stages: StageRecord[];
  result_url?: string;
}

export interface QualityEnhancements {
  reference_selection?: boolean;
  separated_reference?: boolean;
  clause_timing?: boolean;
  speech_control?: "baseline" | "controlled" | "continuation";
  phonemes?: Record<string, string>;
  boundary_planning?: boolean;
  color_mode?: "baseline" | "stable_skin";
  crop_mode?: "fixed" | "tracked";
  learned_video_checks?: boolean;
}

export async function createJob(
  video: File,
  target_language: string,
  opts: { quality_enhancements?: QualityEnhancements; pronunciations?: Record<string,string>; tts_backend?: TtsBackend; speech_style?: "neutral" | "conversational"; voice_conditioning?: "cross_lingual" | "in_context"; source_language?: string; lipsync_backend?: LipsyncBackend; mode?: "stream" | "fast" | "quality" | "dub" } = {}
): Promise<{ job_id: string; status: string; created_at: string }> {
  const fd = new FormData();
  fd.append("video", video);
  fd.append("target_language", target_language);
  if (opts.tts_backend) fd.append("tts_backend", opts.tts_backend);
  let pronunciations = opts.pronunciations;
  if (pronunciations === undefined && typeof window !== "undefined") {
    const saved = localStorage.getItem("translation-pronunciations-v1");
    if (saved) {
      try {
        const value = JSON.parse(saved);
        if (!value || Array.isArray(value) || typeof value !== "object" || Object.entries(value).some(([k,v])=>!k.trim()||typeof v!=="string"||!v.trim())) throw new Error("invalid");
        pronunciations = value;
      } catch { throw new Error("The saved pronunciation profile is invalid. Update it in Translation studio."); }
    }
  }
  fd.append("options_json", JSON.stringify({ pronunciations: pronunciations || {}, speech_style: opts.speech_style || "neutral", voice_conditioning: opts.voice_conditioning || "cross_lingual", translation_profile: opts.mode === "quality" ? "quality" : "fast", ...(opts.quality_enhancements ? { quality_enhancements: opts.quality_enhancements } : {}) }));
  if (opts.mode) fd.append("mode", opts.mode);
  if (opts.source_language) fd.append("source_language", opts.source_language);
  if (opts.lipsync_backend) fd.append("lipsync_backend", opts.lipsync_backend);

  const res = await fetch(`${API_BASE_URL}/jobs`, { method: "POST", body: fd });
  if (!res.ok) {
    throw await responseError(res);
  }
  return res.json();
}

export async function getJob(jobId: string): Promise<JobRecord> {
  const res = await fetch(`${API_BASE_URL}/jobs/${jobId}`);
  if (!res.ok) throw await responseError(res);
  return res.json();
}

export function openJobEventStream(
  jobId: string,
  onEvent: (event: string, data: any) => void,
  onError?: (e: Event) => void
): EventSource {
  const url = `${API_BASE_URL}/jobs/${jobId}/events`;
  const es = new EventSource(url);
  const handle = (name: string) => (ev: MessageEvent) => {
    if (typeof ev.data !== "string") return; // Transport errors should reconnect.
    let parsed: any = ev.data;
    try {
      parsed = JSON.parse(ev.data);
    } catch {
      /* keep as string */
    }
    onEvent(name, parsed);
    // A sealed preview playlist can precede final mux and delivery checks.
    if (name === "job_completed" || name === "error") es.close();
  };
  // Listen for the named events the backend emits.
  for (const name of [
    "snapshot",
    "job_started",
    "stage_started",
    "stage_progress",
    "stage_completed",
    "stage_skipped",
    "pipeline_etas",
    "stream_plan",
    "stream_span_audio",
    "stream_segment",
    "job_completed",
    "error",
    "ping",
    "stream_end",
  ]) {
    es.addEventListener(name, handle(name) as EventListener);
  }
  if (onError) es.onerror = onError;
  return es;
}

export async function listJobs(limit = 100): Promise<JobRecord[]> {
  const res = await fetch(`${API_BASE_URL}/jobs?limit=${limit}`, { cache: "no-store" });
  if (!res.ok) throw await responseError(res);
  return (await res.json()).jobs as JobRecord[];
}

export function artifactUrl(jobId: string, name: string): string {
  return `${API_BASE_URL}/jobs/${jobId}/artifacts/${name}`;
}

export function finalVideoPath(job: JobRecord): string | null {
  const stage = job.stages.find(s => s.name === "mux");
  const path = stage?.output?.path;
  return job.status === "completed" && stage?.status === "done" && typeof path === "string" && path.length > 0 ? path : null;
}
