"use client";

import { useEffect, useRef, useState } from "react";
import { artifactUrl, finalVideoPath, type JobRecord } from "../lib/api";
import { TranslationQuality } from "./TranslationQuality";

export type StreamProgress = {
  ready_seconds: number; total_seconds: number; rate: number; can_play: boolean; index: number; kind: string;
};

const time = (seconds: number) => `${Math.floor(seconds / 60)}:${Math.floor(seconds % 60).toString().padStart(2, "0")}`;
const labels: Record<string, string> = { audio: "Preparing audio", transcribe: "Transcribing speech", translate: "Translating dialogue", tts: "Creating translated speech", lipsync: "Rendering translated video", stabilize: "Preparing video", poststabilize: "Finishing video", mux: "Exporting and checking video" };

/** Early playback is a preview; only a completed, exported job is downloadable.
 * Keep the growing playlist attached through final export so playback continues. */
export function StreamPlayer({ job, progress, ended }: { job: JobRecord; progress: StreamProgress | null; ended: boolean }) {
  const video = useRef<HTMLVideoElement>(null);
  const [playable, setPlayable] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [mediaError, setMediaError] = useState<string | null>(null);
  const [streamFailed, setStreamFailed] = useState(false);
  const [reload, setReload] = useState(0);
  const path = finalVideoPath(job);
  const finalUrl = path ? artifactUrl(job.job_id, path) : null;
  const hasStream = !!progress && progress.ready_seconds > 0;
  const usingStream = hasStream && !streamFailed;
  const url = usingStream ? artifactUrl(job.job_id, "stream.m3u8") : finalUrl;

  useEffect(() => {
    const element = video.current;
    if (!element || !url) return;
    let cancelled = false;
    let instance: import("hls.js").default | null = null;
    setPlayable(false); setMediaError(null); setPlaying(false); setWaiting(false);
    (async () => {
      if (!usingStream || element.canPlayType("application/vnd.apple.mpegurl")) {
        element.src = url;
        element.load();
        return;
      }
      const Hls = (await import("hls.js")).default;
      if (cancelled) return;
      if (!Hls.isSupported()) { setStreamFailed(true); setMediaError("Early playback is unavailable in this browser. The final video will be available when ready."); return; }
      instance = new Hls({ lowLatencyMode: false, maxBufferLength: 60, startPosition: 0 });
      instance.on(Hls.Events.ERROR, (_, data) => {
        if (data.fatal && !cancelled) { setPlayable(false); setStreamFailed(true); setMediaError("The preview could not load. Reload the preview or wait for the final download."); }
      });
      instance.loadSource(url); instance.attachMedia(element);
    })().catch(() => { if (!cancelled) { setStreamFailed(true); setMediaError("The preview could not load. Wait for the final download."); } });
    return () => { cancelled = true; instance?.destroy(); element.removeAttribute("src"); element.load(); };
  }, [url, usingStream, reload]);

  async function play() {
    try { await video.current?.play(); setMediaError(null); }
    catch { setMediaError("Playback could not start. Press Play now to try again."); }
  }

  const total = Math.max(0, progress?.total_seconds || job.source_duration_seconds || 0);
  const ready = finalUrl ? total : Math.min(total, Math.max(0, progress?.ready_seconds || 0));
  const percent = total > 0 ? Math.round(ready / total * 100) : null;
  const remaining = Math.max(0, total - ready);
  const rate = progress?.rate || 0;
  // Remaining media must be divided by production rate to get wall time.
  const recommended = remaining === 0 || (Number.isFinite(rate) && rate > 0 && ready >= Math.max(0, remaining * (1 / rate - 1)) + 2);
  const stopped = ["failed", "cancelled", "cancelling"].includes(job.status);
  const unavailable = job.status === "completed" && !finalUrl;
  const phase = finalUrl ? "Ready to download" : job.status === "failed" ? "Translation needs attention" : job.status === "cancelled" ? "Translation cancelled" : job.status === "cancelling" ? "Cancelling translation" : job.status === "completed" ? "Final video unavailable" : ended ? "Finishing export and quality checks" : labels[job.current_stage || ""] || "Waiting to start";
  const stage = job.stages.find(s => s.name === job.current_stage);
  const stagePercent = stage?.progress != null && Number.isFinite(stage.progress) ? Math.round(Math.max(0, Math.min(1, stage.progress)) * 100) : null;

  return <section className="project-playback project-panel" aria-label="Translated video">
    <div className="project-playback-heading"><h2>Your translated video</h2><span role="status">{phase}</span></div>
    <div className="project-playback-stage">
      <video ref={video} controls={!!url} controlsList="nodownload" playsInline preload="auto" aria-label="Translated video preview" hidden={!url}
        onCanPlay={() => { setPlayable(true); setWaiting(false); }}
        onPlaying={() => { setPlaying(true); setWaiting(false); }}
        onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)}
        onWaiting={() => setWaiting(true)}
        onError={() => { setPlayable(false); if (usingStream) setStreamFailed(true); setMediaError("The video could not load. Reload the preview or use the final download when ready."); }} />
      {!url && <div className="project-playback-placeholder"><span aria-hidden="true">▶</span><p>{stopped || unavailable ? "No preview is available." : "Your preview will appear as sections finish rendering."}</p></div>}
    </div>
    <div className="project-playback-progress">
      <div className="project-playback-heading"><span>Video rendered</span><span>{total > 0 ? `${time(ready)} / ${time(total)} · ${percent}%` : "Waiting for video duration"}</span></div>
      <div className="project-meter" role="progressbar" aria-label="Video rendered" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent ?? undefined} aria-valuetext={percent === null ? "Preparing" : `${percent}% rendered`}><span style={{ width: `${percent ?? 0}%` }} /></div>
      {!finalUrl && !stopped && !unavailable && <div className="project-export-progress"><span>{phase}{stagePercent !== null ? ` · ${stagePercent}% of this stage` : "…"}</span><div className="project-meter" role="progressbar" aria-label="Current stage" aria-valuemin={0} aria-valuemax={100} aria-valuenow={stagePercent ?? undefined}><span className={stagePercent === null ? "is-indeterminate" : ""} style={{ width: `${stagePercent ?? 30}%` }} /></div></div>}
    </div>
    <div className="project-playback-actions">
      <button className="project-primary" disabled={!playable || playing} onClick={play}><span aria-hidden="true">▶</span>{playing ? "Playing" : "Play now"}</button>
      {finalUrl ? <a className="project-secondary" href={finalUrl} download>Download video <span aria-hidden="true">↓</span></a> : <button className="project-secondary" disabled title="Available after final export completes">Download video <span aria-hidden="true">↓</span></button>}
      <p role="status">{stopped || unavailable ? "Final download is unavailable for this job." : waiting && playing ? "Buffering more video…" : playable ? finalUrl ? "Final video ready." : ended ? "Preview ready. Final export is still processing." : recommended ? "Preview ready. Enough video is buffered at the current render rate." : "Preview ready. Playback may pause while more video renders." : url ? "Loading preview…" : "Preparing your preview…"}</p>
    </div>
    {mediaError && <p className="project-error" role="alert">{mediaError}</p>}
    {mediaError && (hasStream || url) && <button className="project-secondary" onClick={() => { if (!finalUrl) setStreamFailed(false); setReload(n => n + 1); }}>Reload preview</button>}
    {job.error && <p className="project-error" role="alert">{job.error}</p>}
    {finalUrl && <TranslationQuality job={job} />}
  </section>;
}
