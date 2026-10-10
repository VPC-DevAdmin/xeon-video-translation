"use client";
import { artifactUrl, type JobRecord } from "../lib/api";
import { mouthFallbackNotice, tbdubNotice, translationModes } from "../lib/translationModes";

export function TranslationQuality({ job }: { job: JobRecord }) {
  const mode = job.mode as keyof typeof translationModes;
  const report = job.stages.find(s => s.name === "lipsync")?.output?.streaming?.quality_report;
  const delivery = job.stages.find(s => s.name === "mux")?.output?.delivery_review;
  return <div className="text-xs leading-relaxed text-ink-400 mt-3 space-y-2">
    {job.tts_backend === "moss" && <p>MOSS-TTS v1.5 · experimental GPU voice with native duration control. Naturalness and identity need listening review.</p>}
    {job.tts_backend === "cosyvoice3" && <p>CosyVoice 3 RL · experimental GPU voice. Speech and timing are checked; naturalness still needs listening review.</p>}
    {(job.mode === 'fast' || job.mode === 'stream') && <p>Fast speech settings skip neural delivery screening and extra quality takes to reduce rendering time. Review pauses, voice delivery and mouth detail.</p>}
    <p>{job.lipsync_backend === "tbdub" ? translationModes[mode]?.description : job.lipsync_backend === "none" ? translationModes.dub.description : `Legacy ${job.lipsync_backend || "lip sync"} render. Review generated speech, facial texture and head turns before sharing.`}</p>
    {job.lipsync_backend === "tbdub" ? <p>{tbdubNotice}</p> : job.lipsync_backend === "latentsync" && <p>{mouthFallbackNotice}</p>}
    {report ? <details className="project-disclosure project-quality-details"><summary>Quality checks & render details</summary>
      {report.quality_enhancements && <p>Experimental quality controls were used. Compare this output with the accepted version before choosing it. Extra analysis and retakes can increase rendering time.</p>}
      {report.quality_enhancements?.clause_timing && <p>{report.clause_timing_assessed_lines || 0} lines checked at internal phrase boundaries. {report.clause_timing_review_lines || 0} lines need review because some phrase mappings were uncertain. Lines without reliable internal boundaries retain the whole-utterance timing check.</p>}
      <p>{report.audited_frames > 0 ? `${report.source_mouth_percent}% of audited speech frames retained the original mouth.` : "Mouth fallback measurements are unavailable for this render."} {report.sped_up_lines} of {report.speech_lines} speech lines needed more than 15% time compression. {report.faster_voice_lines || 0} lines used a faster voice setting.{report.last_resort_lines > 0 && ` ${report.last_resort_lines} lines required extra duration fitting; listen for rushed speech.`}</p>
      {report.content_uncertain_lines > 0 && <p>{report.content_uncertain_lines} lines need listening review because automatic speech verification was uncertain.</p>}
      {report.continuous_speech_bank_lines > 0 && <p>{report.continuous_speech_bank_lines} complete utterances selected from {report.speech_candidates_tested} candidates after speech checks. {report.recognizer_disagreement_lines || 0} lines have recognizer disagreements to review. Ranking uses diagnostic scores; it does not certify naturalness.</p>}
      {report.onset_advanced_lines > 0 && <p>{report.onset_advanced_lines} lines used existing leading padding to reduce compression; the largest onset shift was {Math.round(report.max_onset_advance_seconds*1000)} ms.</p>}
      {delivery && <p>Final export checked: {delivery.video.frames} frames decoded, uniform frame timing, and {delivery.content_failed_lines} failed speech checks. Naturalness and mouth detail still need viewing.</p>}
      {report.temporal_review_seconds?.length > 0 && <p>Review mouth transitions near {report.temporal_review_seconds.slice(0,8).map((t:number)=>`${t.toFixed(1)}s`).join(", ")}. See the report for all flagged frames.</p>}
      {report.appearance_review_seconds?.length > 0 && <p>Texture and face appearance flags need visual review. These are source comparisons, not a human quality rating.</p>}
      <a className="underline text-accent-soft" href={artifactUrl(job.job_id, "quality_report.json")} download>Download quality report</a>
      {report.duration_adapted_lines != null && <p>{report.duration_adapted_lines} lines adapted for timing. {report.early_finish_lines} lines still finish more than half a second early. Original transcript and original translation wording are preserved for review.</p>}
      {report.spoken_timing_checked_lines > 0 && <p>{report.spoken_timing_checked_lines} lines checked against actual source speech endings and pause lengths, with {report.spoken_timing_retries} timing retries. {report.spoken_timing_failed_lines} timing failures. Silence padding does not count as speech.</p>}
      {report.automatic_quality_checked_lines > 0 && <p>GPU delivery screening: {report.automatic_quality_checked_lines} utterances checked, {report.automatic_quality_retries} delivery retakes, and {report.automatic_quality_failed_lines} failures. Checks compare pitch holds, interruptions, repeated audio and clipping against the source. {report.automatic_quality_review_lines || 0} lines have uncertain pitch evidence. Neural quality scores are advisory; listening review remains necessary.</p>}
      {delivery?.automatic_quality_checked_lines > 0 && <p>Encoded audio delivery rechecked: {delivery.automatic_quality_failed_lines} failures across {delivery.automatic_quality_checked_lines} utterances.</p>}
      {delivery?.timing_checked_lines > 0 && <p>Encoded audio timing rechecked: {delivery.timing_failed_lines} failures across {delivery.timing_checked_lines} lines.</p>}
    </details> : job.status === "completed" && job.lipsync_backend !== "none" && <p>This render has no quality audit. Review head turns, facial texture and speech by ear.</p>}
  </div>;
}
