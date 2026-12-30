"use client";

import { translationModes, tbdubNotice } from "./lib/translationModes";
import { useEffect, useRef, useState } from "react";
import { ProjectShell } from "./components/ProjectShell";
import { SourcePreview } from "./components/SourcePreview";
import { useJobRefresh } from "./lib/useJobRefresh";
import { Uploader } from "./components/Uploader";
import { LanguagePicker } from "./components/LanguagePicker";

import { PipelineView } from "./components/PipelineView";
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
  useJobRefresh(job, setJob);

  useEffect(() => {
    return () => {
      esRef.current?.close();
    };
  }, []);

  async function onTranslate() {
    if (!file) return;
    setSubmitting(true);
    esRef.current?.close();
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
          eventName === "stream_end" ||
          eventName === "job_completed" ||
          eventName === "error"
        ) {
          try {
            const next = await getJob(created.job_id);
            setJob(previous => previous?.job_id === created.job_id ? next : previous);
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
    <ProjectShell title="Translate video" description="A new language. The same people.">
      <section className="project-translation-grid">
        <div className="project-media-panel">{file && <SourcePreview file={file} />}<Uploader file={file} onFile={setFile} /></div>
        <div className="project-panel project-translate-controls flex flex-col gap-4">
          <LanguagePicker value={target} onChange={setTarget} />
          <label className="text-sm">Translation mode
            <select aria-describedby="mode-tradeoffs" value={mode} onChange={e => setMode(e.target.value as typeof mode)} className="block w-full mt-1 bg-ink-800 border border-ink-600 rounded p-2">
              {Object.entries(translationModes).map(([key, value]) => <option key={key} value={key}>{value.label}</option>)}
            </select>
          </label>
          <p id="mode-tradeoffs" className="text-xs leading-relaxed text-ink-400">{translationModes[mode].description} {mode !== "dub" && tbdubNotice}</p>
          <details className="project-disclosure text-sm">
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
            className="project-primary"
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
        <div role="alert" className="project-error">
          {error}
        </div>
      )}

      {job && <StreamPlayer key={job.job_id} job={job} progress={stream} ended={streamEnded} />}
      {job && <details className="project-disclosure project-progress">
        <summary>Detailed progress · {job.status}</summary>
        <PipelineView job={job} />
      </details>}

      <FinishedJobs refreshKey={job ? `${job.job_id}:${job.status}` : undefined} />

    </ProjectShell>
  );
}
