"use client";
import { ProjectShell } from "../components/ProjectShell";
import { TranslationQuality } from "../components/TranslationQuality";
import { useEffect, useRef, useState } from "react";
import { API_BASE_URL as API, artifactUrl, JobRecord, responseError } from "../lib/api";

type Segment={start:number;end:number;text:string;speaker?:string};
type Document={segments:Segment[];review_issues?:{segment:number;issues:string[]}[]};
type Job=JobRecord & {options?:Record<string,any>;parent_job_id?:string;queue_position?:number};
async function request(path:string,init?:RequestInit) {
  const response=await fetch(`${API}${path}`,init);
  if(!response.ok) throw await responseError(response);
  return response.json();
}
export default function Studio() {
  const [search,setSearch]=useState("");
  const [filter,setFilter]=useState("all");
  const selection=useRef(0);
  const [jobs,setJobs]=useState<Job[]>([]),[job,setJob]=useState<Job|null>(null);
  const [translation,setTranslation]=useState<Document|null>(null),[transcript,setTranscript]=useState<Document|null>(null);
  const [options,setOptions]=useState<Record<string,any>>({}),[glossary,setGlossary]=useState("{}");
  const [pronunciations,setPronunciations]=useState("{}");
  const [ttsBackend,setTtsBackend]=useState("auto");
  const [voices,setVoices]=useState<string[]>([]),[source,setSource]=useState("");
  const [error,setError]=useState(""),[busy,setBusy]=useState(false),[token,setToken]=useState("");
  const [preview,setPreview]=useState("");const previewRef=useRef("");
  const terminal=!!job&&["completed","failed","cancelled"].includes(job.status);
  async function refresh() { try { setJobs((await request("/jobs?limit=100")).jobs); } catch(e) {setError(e instanceof Error ? e.message : String(e));} }
  useEffect(()=>{void refresh();const id=setInterval(refresh,3000);return()=>{clearInterval(id);if(previewRef.current)URL.revokeObjectURL(previewRef.current);};},[]);
  useEffect(()=>{if(job){const next=jobs.find(j=>j.job_id===job.job_id);if(next)setJob(next);}},[jobs]);
  useEffect(()=>{const id=new URLSearchParams(window.location.search).get("job");if(id)void select(id);},[]);
  const visibleJobs=jobs.filter(j=>(filter==="all" || (filter==="active" ? ["queued","running","cancelling"].includes(j.status) : j.status===filter)) && (j.input_filename||j.job_id).toLowerCase().includes(search.toLowerCase()));
  async function select(id:string) {
    const version=++selection.current;
    setTranslation(null);setTranscript(null);setSource("");
    setError("");setBusy(true);
    try {
      const next=await request(`/jobs/${id}`);if(version!==selection.current)return;setJob(next);setTtsBackend(next.tts_backend||"auto");setOptions(next.options||{});setGlossary(JSON.stringify(next.options?.glossary||{},null,2));
      setPronunciations(JSON.stringify(next.options?.pronunciations||{},null,2));
      async function doc(name:string) {const r=await fetch(artifactUrl(id,name));return r.ok?r.json():null;}
      const [t,s,a]=await Promise.all([doc("translation.json"),doc("transcript.json"),request(`/jobs/${id}/artifacts`)]);
      if(version!==selection.current)return;
      setTranslation(t);setTranscript(s);setSource(a.artifacts.find((f:any)=>f.name.startsWith("input."))?.name||"");
    }catch(e){if(version===selection.current)setError(e instanceof Error ? e.message : String(e));}finally{if(version===selection.current)setBusy(false);}
  }
  async function action(path:string,method="POST",body?:unknown) {
    setBusy(true);setError("");
    try{const result=await request(path,{method,headers:{"Content-Type":"application/json"},body:body===undefined?undefined:JSON.stringify(body)});await refresh();if(result.job_id)await select(result.job_id);if(method==="DELETE")setJob(null);}
    catch(e){setError(e instanceof Error ? e.message : String(e));}finally{setBusy(false);}
  }
  async function revise(kind:"translation"|"transcript"|"options") {
    if(!job)return;
    let terms;try{terms=JSON.parse(glossary);}catch{setError("Glossary must be a JSON object mapping source terms to translated terms.");return;}
    let spoken;try{spoken=JSON.parse(pronunciations);}catch{setError("Pronunciations must be a JSON object, for example VectorPath mapped to Vector Path.");return;}
    const body:any={tts_backend:ttsBackend,options:{...options,glossary:terms,pronunciations:spoken}};
    if(kind==="translation")body.translation=translation?.segments.map(s=>s.text);
    if(kind==="transcript"){body.transcript=transcript?.segments.map(s=>s.text);body.speakers=transcript?.segments.map(s=>s.speaker||"speaker_1");}
    await action(`/jobs/${job.job_id}/revise`,"POST",body);
  }
  async function voicePreview(){
    setBusy(true);setError("");try{
      const response=await fetch(`${API}/speech/preview`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({voice:options.voice,language:job?.target_language||"en"})});
      if(!response.ok)throw new Error(await response.text());
      if(previewRef.current)URL.revokeObjectURL(previewRef.current);previewRef.current=URL.createObjectURL(await response.blob());setPreview(previewRef.current);
    }catch(e){setError(e instanceof Error ? e.message : String(e));}finally{setBusy(false);}
  }
  return <ProjectShell title="Translation studio" description="Review, refine and share your videos.">
    <details className="project-disclosure project-account"><summary>Account access</summary><div className="flex gap-2 mt-3"><input aria-label="Access token" type="password" value={token} onChange={e=>setToken(e.target.value)} className="bg-ink-800 p-2"/><button onClick={async()=>{const r=await fetch('/auth',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token})});if(!r.ok)setError('Sign-in failed');else{setToken('');setError('');await refresh();}}}>Sign in</button><button onClick={async()=>{await fetch('/auth',{method:'DELETE'});setJobs([]);setJob(null);}}>Sign out</button></div></details>
    {error&&<p role="alert" className="text-red-300">{error}</p>}
    <section className="project-panel project-library"><div className="project-library-toolbar"><h2>Video library</h2><div className="project-library-filters"><input type="search" aria-label="Search videos" placeholder="Search videos…" value={search} onChange={e=>setSearch(e.target.value)}/><select aria-label="Filter videos" value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">All statuses</option><option value="active">In progress</option><option value="completed">Completed</option><option value="failed">Needs attention</option><option value="cancelled">Cancelled</option></select><a className="project-primary" href="/">New translation <span aria-hidden="true">＋</span></a></div></div><div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead><tr><th>Source</th><th>Language</th><th>Status</th><th>Queue</th></tr></thead><tbody>{visibleJobs.map(j=><tr key={j.job_id} className="border-t border-ink-700"><td><button className="project-job-link" aria-pressed={job?.job_id===j.job_id} onClick={()=>select(j.job_id)}>{j.input_filename||j.job_id.slice(0,8)}</button></td><td>{j.target_language}</td><td><span className={`project-status is-${j.status}`}>{j.status}</span></td><td>{j.queue_position||"—"}</td></tr>)}</tbody></table></div>{!visibleJobs.length&&<div className="project-empty"><p>{jobs.length ? "No videos match your search." : "Your videos will appear here."}</p><a href="/">Upload a video to begin →</a></div>}</section>
    {job&&<>
      <section className="project-panel project-review space-y-3" aria-busy={busy}><h2 className="text-xl">{job.input_filename} · {job.status}</h2>{job.error&&<p className="text-red-300">{job.error}</p>}
        <details className="project-disclosure"><summary>Job actions & downloads</summary><div className="flex flex-wrap gap-4">
          {!terminal&&<button disabled={busy} onClick={()=>action(`/jobs/${job.job_id}/cancel`)}>Cancel</button>}
          {terminal&&<><button disabled={busy} onClick={()=>action(`/jobs/${job.job_id}/revise`,"POST",{})}>Retry from checkpoint</button><button disabled={busy} onClick={()=>{if(window.confirm("Delete this job and all its files? This cannot be undone."))void action(`/jobs/${job.job_id}`,"DELETE");}}>Delete job and files</button>{job.lipsync_backend !== "tbdub" && <button disabled={busy} onClick={()=>action(`/jobs/${job.job_id}/revise`,"POST",{lipsync_backend:"tbdub",from_stage:"tts"})}>Render a new version with TBDub</button>}<a href={`${API}/jobs/${job.job_id}/bundle`}>Download bundle</a></>}
          {translation&&<><a href={`${API}/jobs/${job.job_id}/subtitles/srt`}>SRT subtitles</a><a href={`${API}/jobs/${job.job_id}/subtitles/vtt`}>WebVTT subtitles</a></>}
        </div></details>
        <div className="grid md:grid-cols-2 gap-4">{source&&<div><h3>Original</h3><video aria-label="Original video" controls preload="metadata" className="w-full" src={artifactUrl(job.job_id,source)}/></div>}{job.status==="completed"&&<div><h3>Translated</h3><video aria-label="Translated video" controls preload="metadata" className="w-full" src={artifactUrl(job.job_id,"final.mp4")}/><div className="flex gap-4 mt-2"><a href={artifactUrl(job.job_id,"final.mp4")} download={`${(job.input_filename||"video").replace(/\.[^.]+$/,"")} · ${job.target_language} · ${job.mode||"job"}.mp4`}>Download video</a><a href={artifactUrl(job.job_id,"translated_audio.wav")}>Download translated audio</a></div></div>}</div>
        <TranslationQuality job={job} />
      </section>
      <details className="project-disclosure project-panel project-options"><summary>Voice and quality options</summary><div className="space-y-3">
        <label className="block">Speech engine <select aria-label="Speech engine" className="bg-ink-800 p-2" value={ttsBackend} onChange={e=>{setTtsBackend(e.target.value);if(['cosyvoice3','moss'].includes(e.target.value))setOptions({...options,voice:null,speaker_voices:{}});}}><option value="auto">Automatic · follows quality mode</option><option value="xtts">XTTS</option><option value="cosyvoice3">CosyVoice 3 RL · experimental</option><option value="moss">MOSS-TTS v1.5 · experimental quality and timing</option><option value="f5tts">F5-TTS · English/Chinese</option><option value="indicf5">IndicF5 · supported Indian languages</option></select></label>
        {ttsBackend==='moss'&&<><p className="text-sm text-ink-400">GPU voice cloning with native duration control in Quality mode. Review pronunciation, voice identity and naturalness. English and Spanish are experimental.</p><label className="block">Delivery <select aria-label="Speech delivery" className="bg-ink-800 p-2" value={options.speech_style||'neutral'} onChange={e=>setOptions({...options,speech_style:e.target.value})}><option value="neutral">Source voice · neutral</option><option value="conversational">Warm and conversational · experimental</option></select></label></>}
        {ttsBackend==='cosyvoice3'&&<><label className="block">Voice conditioning <select aria-label="Voice conditioning" className="bg-ink-800 p-2" value={options.voice_conditioning||'cross_lingual'} onChange={e=>setOptions({...options,voice_conditioning:e.target.value})}><option value="cross_lingual">Voice only</option><option value="in_context">Voice and source phrasing · experimental</option></select></label><label className="block">Delivery <select aria-label="Speech delivery" className="bg-ink-800 p-2" value={options.speech_style||'neutral'} onChange={e=>setOptions({...options,speech_style:e.target.value})}><option value="neutral">Neutral</option><option value="conversational">Warm and conversational · experimental</option></select><p className="text-sm text-ink-400">Clones each source speaker on GPU. Extra quality passes can take longer; review pronunciation, timing and identity. Bundled XTTS voices apply only to XTTS.</p></label></>}
        <button disabled={busy} onClick={async()=>{setBusy(true);try{setVoices((await request('/speech/voices')).voices);}catch(e){setError(e instanceof Error ? e.message : String(e));}finally{setBusy(false);}}}>Load available voices</button>
        <select aria-label="Voice" disabled={["cosyvoice3","moss"].includes(ttsBackend)} className="bg-ink-800 p-2 ml-3" value={options.voice||""} onChange={e=>setOptions({...options,voice:e.target.value||null})}><option value="">Use source voice</option>{voices.map(v=><option key={v}>{v}</option>)}</select>
        <button disabled={!options.voice||busy} onClick={voicePreview}>Preview voice</button>{preview&&<audio controls autoPlay src={preview}/>}
        <div className="grid sm:grid-cols-2 gap-2">{[["windowed_lipsync","Render in bounded windows"],["rewrite_overruns","Try shorter translations when speech overruns"],["alignment","Align words to audio"],["diarization","Detect speakers"],["background_audio","Preserve background audio"]].map(([key,label])=><label key={key}><input type="checkbox" checked={!!options[key]} onChange={e=>setOptions({...options,[key]:e.target.checked})}/> {label}</label>)}</div>
        <p className="text-sm text-ink-400">Alignment, speaker detection and background separation require the optional audio-quality service. Duration rewriting uses Ollama.</p>
        {[...new Set(transcript?.segments.map(s=>s.speaker||"speaker_1")||[])].map(speaker=><label key={speaker} className="block">Voice for {speaker} <select aria-label={`Voice for ${speaker}`} disabled={["cosyvoice3","moss"].includes(ttsBackend)} className="bg-ink-800 p-2" value={options.speaker_voices?.[speaker]||""} onChange={e=>{const mapping={...options.speaker_voices};if(e.target.value)mapping[speaker]=e.target.value;else delete mapping[speaker];setOptions({...options,speaker_voices:mapping});}}><option value="">Use default voice</option>{voices.map(v=><option key={v}>{v}</option>)}</select></label>)}
        <label className="block">Background volume <input aria-label="Background volume" type="range" min="0" max="1" step="0.05" value={options.background_gain??.35} onChange={e=>setOptions({...options,background_gain:Number(e.target.value)})}/></label>
        <label className="block">Terminology glossary<textarea aria-label="Glossary" className="block w-full bg-ink-800 p-2 font-mono" value={glossary} onChange={e=>setGlossary(e.target.value)}/></label>
        <details><summary>Pronunciation profile</summary><div className="space-y-2 mt-2">
          <p className="text-sm text-ink-400">Keep names written correctly while guiding their spoken spelling. Example: {`{"VectorPath":"Vector Path"}`}. Saved profiles apply to new uploads. Save an empty object to clear one.</p>
          <textarea aria-label="Pronunciations" className="block w-full bg-ink-800 p-2 font-mono" value={pronunciations} onChange={e=>setPronunciations(e.target.value)}/>
          <button onClick={()=>{try{const value=JSON.parse(pronunciations);if(!value||Array.isArray(value)||typeof value!=="object"||Object.entries(value).some(([k,v])=>!k.trim()||typeof v!=="string"||!v.trim()))throw new Error("invalid");localStorage.setItem("translation-pronunciations-v1",JSON.stringify(value));setError("");}catch{setError("Enter a JSON object with nonempty written and spoken terms.");}}}>Save profile on this browser</button>
          <button className="ml-3" onClick={()=>{try{const value=localStorage.getItem("translation-pronunciations-v1");if(value)setPronunciations(JSON.stringify(JSON.parse(value),null,2));else setError("No saved pronunciation profile yet.");}catch{setError("The saved profile could not be read.");}}}>Use saved profile</button>
        </div></details>
        <button disabled={!terminal||busy} onClick={()=>revise('options')}>Apply options in a new version</button>
      </div></details>
      {[["Transcript",transcript,setTranscript,"transcript"],["Translation",translation,setTranslation,"translation"]].map(([label,document,setDocument,kind]:any)=>document&&<section key={kind} className="project-panel project-editor space-y-2"><h2 className="text-xl">{label}</h2>{document.review_issues?.map((issue:any)=><p key={issue.segment} className="text-amber-300">Segment {issue.segment+1}: {issue.issues.join('; ')}</p>)}{document.segments.map((s:Segment,i:number)=><div key={i} className="project-segment"><span>{s.start.toFixed(2)}–{s.end.toFixed(2)}</span><div><textarea aria-label={`${label} segment ${i+1}`} className="w-full bg-ink-800 p-2" value={s.text} onChange={e=>setDocument({...document,segments:document.segments.map((x:Segment,k:number)=>k===i?{...x,text:e.target.value}:x)})}/>{kind==='transcript'&&<input aria-label={`Speaker ${i+1}`} className="bg-ink-800 p-1" value={s.speaker||'speaker_1'} onChange={e=>setDocument({...document,segments:document.segments.map((x:Segment,k:number)=>k===i?{...x,speaker:e.target.value}:x)})}/>}</div></div>)}<button disabled={!terminal||busy} onClick={()=>revise(kind)}>Save {kind} and regenerate changed work</button></section>)}
    </>}
  </ProjectShell>;
}
