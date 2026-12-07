"use client";

import { translationModes, mouthFallbackNotice } from "./lib/translationModes";
import { useEffect, useRef, useState } from "react";
import { Uploader } from "./components/Uploader";
import { LanguagePicker } from "./components/LanguagePicker";

import { PipelineView } from "./components/PipelineView";
import { ResultPlayer } from "./components/ResultPlayer";
import { FinishedJobs } from "./components/FinishedJobs";
import { StreamPlayer, type StreamProgress } from "./components/StreamPlayer";
import {
  createJob,
  getJob,
  openJobEventStream,
  type JobRecord,
  type TtsBackend,

} from "./lib/api";

export default function HomePage() {
  const [file, setFile] = useState<File | null>(null);
  const [target, setTarget] = useState("es");
  const [mode, setMode] = useState<"stream" | "fast" | "quality" | "dub">("quality");
  const [ttsBackend, setTtsBackend] = useState<TtsBackend>("auto");
  const [voiceConditioning, setVoiceConditioning] = useState<"cross_lingual" | "in_context">("in_context");
  const [speechStyle, setSpeechStyle] = useState<"neutral" | "conversational">("neutral");
  const [stream, setStream] = useState<StreamProgress | null>(null);
  const [streamEnded, setStreamEnded] = useState(false);
  const [job, setJob] = useState<JobRecord | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const esRef = useRef<EventSource | null>(null);

  useEffect(() => {
    return () => {
      esRef.current?.close();
    };
  }, []);

  async function onTranslate() {
    if (!file) return;
    setSubmitting(true);
    setError(null);
    setJob(null);
    setStream(null); setStreamEnded(false);
    try {
      const created = await createJob(file, target, { mode, tts_backend: ttsBackend, speech_style: speechStyle, voice_conditioning: voiceConditioning });
      // Hydrate initial JobRecord, then subscribe to events.
      const initial = await getJob(created.job_id);
      setJob(initial);

      esRef.current?.close();
      esRef.current = openJobEventStream(created.job_id, async (eventName, data) => {
        // For high-frequency stage_progress events, patch the stage in-place
        // rather than re-fetching the whole job record.
        if (eventName === "stream_segment") { setStream(data as StreamProgress); return; }
        if (eventName === "job_completed" || eventName === "stream_end") setStreamEnded(true);
        if (eventName === "stage_progress") {
          setJob((prev) => {
            if (!prev) return prev;
            return {
              ...prev,
              stages: prev.stages.map((s) =>
                s.name === data.stage ? { ...s, progress: data.percent } : s
              ),
            };
          });
          return;
        }
        if (
          eventName === "snapshot" ||
          eventName === "stage_completed" ||
          eventName === "stage_started" ||
          eventName === "stage_skipped" ||
          eventName === "pipeline_etas" ||
          eventName === "job_completed" ||
          eventName === "error"
        ) {
          try {
            const next = await getJob(created.job_id);
            setJob(next);
          } catch {
            /* tolerate transient errors */
          }
        }
      });
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setSubmitting(false);
    }
  }

  const canSubmit = !!file && !submitting && !["queued", "running", "cancelling"].includes(job?.status ?? "");

  return (
    <main className="max-w-5xl mx-auto px-6 py-10">
      <header className="mb-8">
        <h1 className="text-3xl font-semibold text-ink-200">polyglot-demo</h1>
        <p className="text-ink-400 mt-1">
          GPU video translation and live voice avatars
        </p>
        <nav className="flex gap-4 mt-4 text-accent"><a href="/studio">Jobs and editor</a><a href="/live">Translate from webcam</a><a href="/avatar">Live voice avatar</a></nav>
      </header>

      <section className="grid md:grid-cols-[1fr_280px] gap-6 items-start mb-6">
        <Uploader file={file} onFile={setFile} />
        <div className="flex flex-col gap-4">
          <LanguagePicker value={target} onChange={setTarget} />
          <label className="text-sm">Translation mode
            <select aria-describedby="mode-tradeoffs" value={mode} onChange={e => setMode(e.target.value as typeof mode)} className="block w-full mt-1 bg-ink-800 border border-ink-600 rounded p-2">
              {Object.entries(translationModes).map(([key, value]) => <option key={key} value={key}>{value.label}</option>)}
            </select>
          </label>
          <p id="mode-tradeoffs" className="text-xs leading-relaxed text-ink-400">{translationModes[mode].description} {mode !== "dub" && mouthFallbackNotice}</p>
          <details className="text-sm">
            <summary className="cursor-pointer text-ink-400">Voice options</summary>
            <label className="block mt-2">Speech engine
              <select value={ttsBackend} onChange={e => setTtsBackend(e.target.value as TtsBackend)} className="block w-full mt-1 bg-ink-800 border border-ink-600 rounded p-2">
                <option value="auto">Established voice · automatic language selection</option>
                <option value="xtts">XTTS · established voice</option>
                <option value="cosyvoice3">CosyVoice 3 RL · experimental quality voice</option>
                <option value="moss">MOSS-TTS v1.5 · experimental quality and timing</option>
              </select>
            </label>
            {ttsBackend === "moss" && <p className="text-xs text-ink-400 mt-2">New GPU voice model with native duration control in Quality mode. Experimental English and Spanish cloning; review pronunciation, identity and naturalness. Preserves source pauses.</p>}
            {ttsBackend === "cosyvoice3" && <>
              <p className="text-xs text-ink-400 mt-2">New GPU voice model. Quality comparison is in progress; timing and pronunciation may vary. Requires the quality voice service. Supports English, Spanish, Chinese, Japanese, Korean, German, French, Italian and Russian.</p>
              <label className="block mt-2">Voice conditioning
                <select value={voiceConditioning} onChange={e => setVoiceConditioning(e.target.value as typeof voiceConditioning)} className="block w-full mt-1 bg-ink-800 border border-ink-600 rounded p-2">
                  <option value="in_context">Voice and source phrasing · experimental</option>
                  <option value="cross_lingual">Voice only · experimental</option>
                </select>
              </label>
            </>}
            {["cosyvoice3", "moss"].includes(ttsBackend) && <>
              <label className="block mt-2">Delivery
                <select value={speechStyle} onChange={e => setSpeechStyle(e.target.value as typeof speechStyle)} className="block w-full mt-1 bg-ink-800 border border-ink-600 rounded p-2">
                  <option value="neutral">Source voice · neutral</option>
                  <option value="conversational">Warm and conversational · experimental</option>
                </select>
              </label>
            </>}
          </details>
          <button
            onClick={onTranslate}
            disabled={!canSubmit}
            className="bg-accent hover:bg-accent-soft disabled:bg-ink-600
                       disabled:text-ink-400 text-white rounded px-4 py-2
                       font-medium transition-colors"
          >
            {submitting ? "Uploading…" : "Translate"}
          </button>
          {job && (
            <div className="text-xs text-ink-400 break-all">
              job: {job.job_id.slice(0, 8)}… · {job.status}
            </div>
          )}
        </div>
      </section>

      {error && (
        <div className="mb-6 p-3 rounded border border-red-700 bg-red-950/40 text-red-200 text-sm">
          {error}
        </div>
      )}

      <section className="mb-8">
        <h2 className="text-sm uppercase tracking-wide text-ink-400 mb-3">
          Pipeline
        </h2>
        <PipelineView job={job} />
      </section>

      {job && (job.mode === "stream" || stream) && job.status !== "completed" && <StreamPlayer jobId={job.job_id} progress={stream} ended={streamEnded} />}
      <ResultPlayer job={job} />
      <FinishedJobs refreshKey={job ? `${job.job_id}:${job.status}` : undefined} />

      <footer className="border-t border-ink-700 pt-4 mt-8 text-xs text-ink-400">
        Outputs are AI-generated and watermarked. See <code>docs/ethics.md</code>.
      </footer>
    </main>
  );
}
