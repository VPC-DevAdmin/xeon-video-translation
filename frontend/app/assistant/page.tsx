"use client";

import { useEffect, useRef, useState } from "react";
import PersonaWizard from "../components/PersonaWizard";
import AssistantIcon from "./AssistantIcon";
import LookupCard, { notesFrom, type LookupState } from "./LookupCard";
import ProductCard, { type Recommendation, type StoreLayout } from "./ProductCard";
import "./assistant.css";

const BASE = process.env.NEXT_PUBLIC_INGEST_BASE_URL || "/ingest";
const LANGUAGES = [["en", "English"], ["es", "Spanish"], ["fr", "French"], ["de", "German"], ["it", "Italian"], ["pt", "Portuguese"], ["ja", "Japanese"], ["zh", "Chinese"]] as const;
type Persona = { id: string; name: string; language: string };
type Phase = "idle" | "preparing" | "connecting" | "live";
type Panel = "settings" | "wizard" | null;
type Reception = { route: string; fps: number; lost: number; pli: number; nack: number; jitter: number; codec: string; dropped: number };

export default function AssistantPage() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [state, setState] = useState("");
  const [detail, setDetail] = useState("");
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [personaId, setPersonaId] = useState("");
  const [language, setLanguage] = useState("en");
  const [panel, setPanel] = useState<Panel>(null);
  const [transcriptOpen, setTranscriptOpen] = useState(false);
  const [uploadMode, setUploadMode] = useState(false);
  const [image, setImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState("");
  const [messages, setMessages] = useState<{ who: string; text: string }[]>([]);
  const [notes, setNotes] = useState<string[]>([]);
  const [lookup, setLookup] = useState<LookupState | null>(null);   // the notes card while the persona looks something up
  const lastQuestion = useRef("");
  const [error, setError] = useState("");
  const [cameraError, setCameraError] = useState("");
  const [countdown, setCountdown] = useState<number | null>(null);
  const [showSelf, setShowSelf] = useState(true);
  const [micOn, setMicOn] = useState(true);
  const [rx, setRx] = useState<Reception | null>(null);
  // Speech engines the server offers (/config); switchable mid-conversation.
  const [voiceEngines, setVoiceEngines] = useState<{ id: string; label: string }[]>([]);
  const [voiceEngine, setVoiceEngine] = useState("");
  // The persona's store (floor plan) and the products it is recommending right now.
  const [storeLayout, setStoreLayout] = useState<StoreLayout | null>(null);
  const [storeNotice, setStoreNotice] = useState<string | null>(null);
  const [products, setProducts] = useState<Recommendation | null>(null);
  const pendingProducts = useRef<Recommendation | null>(null);
  const rxPrev = useRef<{ frames: number; t: number } | null>(null);
  const stage = useRef<HTMLVideoElement>(null);
  const selfView = useRef<HTMLVideoElement>(null);
  const peer = useRef<RTCPeerConnection | null>(null);
  const media = useRef<MediaStream | null>(null);
  const camera = useRef<MediaStream | null>(null);
  const session = useRef<string | null>(null);
  const channel = useRef<RTCDataChannel | null>(null);
  const replyAt = useRef<number | null>(null);
  const callGeneration = useRef(0);
  // Lip sync: the floor both receivers start with, and the video's current target.
  const syncFloor = useRef(0);
  const videoTarget = useRef(0);
  useEffect(() => () => end(), []);
  const active = phase !== "idle";
  const connected = phase === "live";
  const persona = personas.find(p => p.id === personaId);

  async function loadPersonas(preferredId?: string) {
    try {
      const response = await fetch("/api/personas");
      if (!response.ok) return;
      const list: Persona[] = (await response.json()).personas;
      setPersonas(list);
      if (preferredId) {
        const selected = list.find(p => p.id === preferredId);
        if (selected) { setPersonaId(selected.id); setLanguage(selected.language); }
      } else if (list[0]) {
        setPersonaId(current => current || list[0].id);
        setLanguage(list[0].language);
      }
    } catch { /* The empty state remains usable for a new face or portrait upload. */ }
  }

  useEffect(() => { void loadPersonas(); }, []);
  useEffect(() => {
    setStoreLayout(null); setStoreNotice(null);
    if (!personaId) return;
    let cancelled = false;
    void fetch(`/api/assistant/store?persona_id=${personaId}`).then(r => r.ok ? r.json() : null).then(store => {
      if (cancelled || !store) return;
      setStoreLayout(store.layout); setStoreNotice(store.notice ?? null);
    }).catch(() => undefined);
    return () => { cancelled = true; };
  }, [personaId]);
  useEffect(() => {
    void fetch(`${BASE}/config`).then(r => r.ok ? r.json() : null).then(config => {
      const engines = Array.isArray(config?.assistantVoiceEngines) ? config.assistantVoiceEngines : [];
      setVoiceEngines(engines);
      setVoiceEngine(current => current || engines[0]?.id || "");
    }).catch(() => undefined);
  }, []);
  useEffect(() => () => end(), []);
  useEffect(() => {
    if (!image) { setImagePreview(""); return; }
    const url = URL.createObjectURL(image);
    setImagePreview(url);
    return () => URL.revokeObjectURL(url);
  }, [image]);
  useEffect(() => {
    if (!panel) return;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const drawer = document.querySelector<HTMLElement>(".aurora-drawer");
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    drawer?.querySelector<HTMLElement>("button")?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") { setPanel(null); return; }
      if (event.key !== "Tab" || !drawer) return;
      const controls = Array.from(drawer.querySelectorAll<HTMLElement>("button:not([disabled]), input:not([disabled]), select:not([disabled]), a[href], [tabindex]:not([tabindex='-1'])"))
        .filter(element => element.getClientRects().length > 0);
      if (!controls.length) return;
      const first = controls[0], last = controls[controls.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    };
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("keydown", onKey); document.body.style.overflow = oldOverflow; previous?.focus(); };
  }, [panel]);
  useEffect(() => {
    const timer = window.setInterval(() => {
      if (replyAt.current === null) return;
      const remaining = (replyAt.current - Date.now()) / 1000;
      if (remaining <= 0) { replyAt.current = null; setCountdown(null); }
      else setCountdown(remaining);
    }, 100);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    const timer = window.setInterval(async () => {
      const pc = peer.current;
      if (!pc || pc.connectionState !== "connected") return;
      try {
        const report = await pc.getStats();
        const codecs: Record<string, string> = {};
        report.forEach(item => { if (item.type === "codec") codecs[item.id] = item.mimeType; });
        let route = "Detecting route";
        report.forEach(item => {
          if (item.type !== "transport" || !item.selectedCandidatePairId) return;
          const pair = report.get(item.selectedCandidatePairId);
          const candidate = pair && report.get(pair.localCandidateId);
          if (candidate) route = `${candidate.candidateType} / ${candidate.relayProtocol || candidate.protocol || "unknown"}`;
        });
        report.forEach(item => {
          if (item.type !== "inbound-rtp" || item.kind !== "video") return;
          const now = Date.now();
          const previous = rxPrev.current;
          const fps = previous ? ((item.framesDecoded - previous.frames) * 1000) / Math.max(1, now - previous.t) : 0;
          rxPrev.current = { frames: item.framesDecoded, t: now };
          setRx({ route, fps: Math.round(fps * 10) / 10, lost: item.packetsLost ?? 0, pli: item.pliCount ?? 0, nack: item.nackCount ?? 0, jitter: Math.round((item.jitter ?? 0) * 1000), codec: codecs[item.codecId] || "", dropped: item.framesDropped ?? 0 });
        });
      } catch { /* Stats are optional and must never interrupt a call. */ }
    }, 2000);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    // Keep the voice on the lips. One late burst of audio over a TCP relay makes Chrome
    // hold audio back ~100 ms for the rest of the call, and its own A/V sync then moves
    // the video only a few ms per second (20-40 s with the voice behind the lips).
    // Each second, move the video's jitter-buffer target by most of the measured
    // offset; back towards the floor once audio no longer needs it.
    const recent: number[] = [];
    const timer = window.setInterval(async () => {
      const pc = peer.current;
      if (!pc || pc.connectionState !== "connected") return;
      const receiver = pc.getReceivers().find(r => r.track?.kind === "video") as (RTCRtpReceiver & { jitterBufferTarget?: number }) | undefined;
      if (!receiver || !("jitterBufferTarget" in receiver)) return;
      try {
        const report = await pc.getStats();
        let audio: number | undefined, video: number | undefined;
        report.forEach(item => {
          if (item.type !== "inbound-rtp" || !item.estimatedPlayoutTimestamp) return;
          if (item.kind === "audio") audio = item.estimatedPlayoutTimestamp;
          if (item.kind === "video") video = item.estimatedPlayoutTimestamp;
        });
        if (audio === undefined || video === undefined) return;
        recent.push(audio - video); if (recent.length > 3) recent.shift();
        const skew = [...recent].sort((a, b) => a - b)[Math.floor(recent.length / 2)];   // median: ignore one noisy sample
        if (Math.abs(skew) < 25) return;
        // Negative: the sound being played is older than the picture, so delay the picture.
        const next = Math.min(1500, Math.max(syncFloor.current, videoTarget.current - 0.8 * skew));
        if (Math.abs(next - videoTarget.current) < 10) return;
        videoTarget.current = next; recent.length = 0;
        receiver.jitterBufferTarget = Math.round(next);
      } catch { /* Sync assistance is best effort and must never interrupt a call. */ }
    }, 1000);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    let cancelled = false;
    if (!connected || !showSelf) {
      camera.current?.getTracks().forEach(track => track.stop());
      camera.current = null;
      if (selfView.current) selfView.current.srcObject = null;
      return;
    }
    void navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240, facingMode: "user" }, audio: false })
      .then(stream => {
        if (cancelled) { stream.getTracks().forEach(track => track.stop()); return; }
        camera.current = stream;
        if (selfView.current) { selfView.current.srcObject = stream; void selfView.current.play().catch(() => undefined); }
        setCameraError("");
      })
      .catch(() => { if (!cancelled) { setCameraError("Camera preview unavailable"); setShowSelf(false); } });
    return () => { cancelled = true; camera.current?.getTracks().forEach(track => track.stop()); camera.current = null; };
  }, [connected, showSelf]);

  function end() {
    callGeneration.current += 1;
    const id = session.current;
    session.current = null;
    if (id) void fetch(`${BASE}/assistant/sessions/${id}`, { method: "DELETE", keepalive: true });
    peer.current?.close(); peer.current = null;
    channel.current = null;
    media.current?.getTracks().forEach(track => track.stop()); media.current = null;
    camera.current?.getTracks().forEach(track => track.stop()); camera.current = null;
    if (stage.current) stage.current.srcObject = null;
    if (selfView.current) selfView.current.srcObject = null;
    replyAt.current = null;
    rxPrev.current = null;
    setLookup(null); setProducts(null); pendingProducts.current = null; setCountdown(null); setRx(null); setPhase("idle"); setState(""); setDetail(""); setMicOn(true);
  }

  async function start() {
    if (!personaId && !image) { setPanel("settings"); return; }
    const generation = ++callGeneration.current;
    const current = () => generation === callGeneration.current;
    setError(""); setMessages([]); setNotes([]); setCameraError("");
    setPhase("preparing"); setState(`Preparing ${persona?.name ?? "the assistant"}…`);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true }, video: false });
      if (!current()) { stream.getTracks().forEach(track => track.stop()); return; }
      media.current = stream;
      const form = new FormData(); form.append("language", language);
      if (personaId) form.append("persona_id", personaId);
      else if (image) form.append("image", image);
      if (voiceEngine) form.append("voice_engine", voiceEngine);
      const created = await fetch(`${BASE}/assistant/sessions`, { method: "POST", body: form });
      if (!created.ok) throw new Error(await created.text());
      const createdId: string = (await created.json()).session_id;
      if (!current()) {
        void fetch(`${BASE}/assistant/sessions/${createdId}`, { method: "DELETE", keepalive: true });
        return;
      }
      session.current = createdId;
      setPhase("connecting"); setState("Connecting…");
      const configResponse = await fetch(`${BASE}/config`);
      if (!configResponse.ok) throw new Error("Unable to load WebRTC configuration");
      const config = await configResponse.json();
      if (!current()) return;
      const pc = peer.current = new RTCPeerConnection({ iceServers: config.assistantIceServers ?? config.iceServers, iceTransportPolicy: config.assistantIceTransportPolicy ?? "all" });
      const incoming = new MediaStream();
      // Server-configured (ASSISTANT_JITTER_BUFFER_MS) so the benchmark can compare floors.
      const bufferTarget = Number.isFinite(config.assistantJitterBufferTargetMs) ? Number(config.assistantJitterBufferTargetMs) : 180;
      syncFloor.current = videoTarget.current = Math.max(0, bufferTarget);
      pc.ontrack = event => {
        if (!current()) return;
        // Apply the same floor to both tracks: TCP retransmissions otherwise
        // leave video catching up while audio keeps playing. Browsers may grow
        // this buffer further when required. Unsupported browsers retain defaults.
        if (bufferTarget > 0 && "jitterBufferTarget" in event.receiver) {
          try { (event.receiver as RTCRtpReceiver & { jitterBufferTarget: number }).jitterBufferTarget = bufferTarget; }
          catch { /* A browser may expose a read-only experimental implementation. */ }
        }
        incoming.addTrack(event.track);
        if (stage.current && stage.current.srcObject !== incoming) stage.current.srcObject = incoming;
      };
      pc.onconnectionstatechange = () => {
        if (!current()) return;
        if (pc.connectionState === "connected") { setPhase("live"); setState("Listening"); setDetail("Say something."); }
        if (pc.connectionState === "failed") { setError("Connection failed; check network or TURN settings."); end(); }
      };
      const events = channel.current = pc.createDataChannel("events");
      events.onmessage = event => {
        if (!current()) return;
        let data: Record<string, any>;
        try { data = JSON.parse(event.data); } catch { return; }
        switch (data.type) {
          case "transcript": lastQuestion.current = String(data.text); setLookup(current => current ? { ...current, question: String(data.text) } : current); setMessages(old => [...old.slice(-19), { who: "You", text: String(data.text) }]); return;
          case "reply": setLookup(current => current ? { ...current, notes: notesFrom(String(data.text)) } : current); setMessages(old => [...old.slice(-19), { who: persona?.name ?? "Assistant", text: String(data.text) }]); return;
          case "products": pendingProducts.current = { items: Array.isArray(data.items) ? data.items : [], aisles: Array.isArray(data.aisles) ? data.aisles : [] }; return;
          case "facts": pendingProducts.current = { items: [], aisles: [], facts: Array.isArray(data.items) ? data.items : [] }; return;
          case "thinking": setProducts(null); pendingProducts.current = null; setState("Thinking…"); setDetail(""); setNotes([]); setLookup(null); lastQuestion.current = ""; return;
          case "acknowledging": setDetail(data.pending ? "Acknowledgement rendering" : "Acknowledging"); return;
          case "filler_ready": if (data.kind === "opener" && data.count === 1) setDetail("Acknowledgement ready"); return;
          case "working": setState(data.mode === "lookup" ? "Looking it up…" : "Thinking…"); if (data.mode === "lookup") setLookup({ question: lastQuestion.current, notes: [], startedAt: Date.now() }); return;
          case "filler": if (data.kind !== "opener") setDetail(`“${data.text}”`); return;
          case "speech_check": setNotes(old => [...old.slice(-2), `“${data.text}”: ${data.fallback ? "stock voice used after cloned takes failed" : `take ${data.takes}, ${Math.round(data.match * 100)}% words matched`}`]); return;
          case "reply_scheduled": replyAt.current = Date.now() + data.start_in * 1000; setState("Thinking…"); setDetail("Preparing a reply"); return;
          case "speaking": if (pendingProducts.current) { setProducts(pendingProducts.current); pendingProducts.current = null; } replyAt.current = null; setCountdown(null); setState("Speaking"); setDetail("Speak to interrupt."); setLookup(null); return;
          case "listening": setState("Listening"); setDetail(""); replyAt.current = null; setCountdown(null); setLookup(null); return;
          case "ready": setDetail("Ready"); return;
          case "greeting": setMessages(old => [...old.slice(-19), { who: persona?.name ?? "Assistant", text: String(data.text) }]); return;
          case "voice": { const label = voiceEngines.find(v => v.id === data.engine)?.label ?? String(data.engine); setDetail(data.preparing ? `${label}: preparing fillers (${data.clips} ready)` : `${label} ready`); return; }
          case "error": setError(String(data.message)); return;
          default: return;
        }
      };
      stream.getAudioTracks().forEach(track => pc.addTrack(track, stream));
      pc.addTransceiver("video", { direction: "recvonly" });
      await pc.setLocalDescription(await pc.createOffer());
      await new Promise<void>(resolve => {
        const done = () => { pc.removeEventListener("icegatheringstatechange", check); resolve(); };
        const timeout = window.setTimeout(done, 4000);
        const check = () => { if (pc.iceGatheringState === "complete") { window.clearTimeout(timeout); done(); } };
        pc.addEventListener("icegatheringstatechange", check); check();
      });
      if (!current()) return;
      const response = await fetch(`${BASE}/assistant/sessions/${createdId}/offer`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(pc.localDescription) });
      if (!response.ok) throw new Error(await response.text());
      const answer = await response.json();
      if (!current()) return;
      await pc.setRemoteDescription(answer);
      await new Promise<void>((resolve, reject) => {
        const timeout = window.setTimeout(() => { pc.removeEventListener("connectionstatechange", check); reject(new Error("Media connection timed out; check TURN settings")); }, 20000);
        const check = () => {
          if (["connected", "failed", "closed"].includes(pc.connectionState)) {
            window.clearTimeout(timeout); pc.removeEventListener("connectionstatechange", check);
            if (pc.connectionState === "connected") resolve(); else reject(new Error("Media connection failed"));
          }
        };
        pc.addEventListener("connectionstatechange", check); check();
      });
      if (!current()) return;
      await stage.current?.play().catch(() => setError("Press play on the video to enable sound."));
    } catch (cause) { if (current()) { setError(String(cause)); end(); } }
  }

  function toggleMic() {
    const next = !micOn;
    media.current?.getAudioTracks().forEach(track => { track.enabled = next; });
    setMicOn(next);
  }

  const portrait = uploadMode && imagePreview ? imagePreview : personaId ? `/api/personas/${encodeURIComponent(personaId)}/portrait` : "";
  const displayName = persona?.name ?? (uploadMode && image ? image.name.replace(/\.[^.]+$/, "") : "Video assistant");
  const status = active ? state || "Preparing…" : personaId || image ? "Your assistant is ready" : "Create a face to begin";
  const subtitle = active ? (countdown !== null ? `Reply in ${Math.ceil(countdown)} s` : detail) : personaId || image ? "Press Start to begin talking" : "Use the person icon to set up your assistant";

  return <main className="aurora-assistant">
    <header className="aurora-header">
      <div className="aurora-brand"><span className="aurora-brand-mark">D</span><strong>Dell Technologies</strong><span className="aurora-brand-rule" /><b>intel</b><small>video assistant</small></div>
      <div className="aurora-tools">
        <a href="/" className="aurora-icon-button" aria-label="Open video studio" title="Video studio"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="m10 8 6 4-6 4z"/></svg></a>
        <span className="aurora-ready"><i />{phase === "live" ? "Connected" : active ? "Connecting" : "Ready"}</span>
        <button className={`aurora-icon-button ${transcriptOpen ? "is-selected" : ""}`} onClick={() => setTranscriptOpen(value => !value)} aria-label={transcriptOpen ? "Hide transcript" : "Show transcript"} aria-pressed={transcriptOpen} title="Transcript"><AssistantIcon name="transcript" /></button>
        <button className="aurora-icon-button" onClick={() => setPanel("wizard")} aria-label="Create a new face" title="Create a new face"><AssistantIcon name="person" /></button>
        <button className="aurora-icon-button" onClick={() => setPanel("settings")} aria-label="Open settings" title="Settings"><AssistantIcon name="settings" /></button>
      </div>
    </header>

    <div className={`aurora-workspace ${transcriptOpen ? "has-transcript" : ""}`}>
      <section className="aurora-call" aria-label="Video assistant">
        <div className="aurora-stage-wrap">
        <div className="aurora-stage">
          {portrait && <img className="aurora-portrait" src={portrait} alt={displayName} />}
          <video ref={stage} autoPlay playsInline className={`aurora-video ${connected ? "is-active" : ""}`} aria-label="Assistant video" />
          <div className="aurora-stage-sheen" />
          {connected && <LookupCard state={lookup} />}
          <div className="aurora-stage-top"><span className="aurora-persona-pill"><i /><span><strong>{displayName}</strong><small>{phase === "live" ? "In conversation" : active ? "Connecting" : "Ready to talk"}</small></span></span>{active && <span className="aurora-hd">LIVE</span>}</div>
          <div className="aurora-stage-bottom"><div className="aurora-status"><span className="aurora-orb">⌁</span><span><strong aria-live="polite">{status}</strong><small>{subtitle}</small></span></div>{active && showSelf && <video ref={selfView} autoPlay playsInline muted className="aurora-self-view" aria-label="Your camera preview" />}</div>
        </div>
        {connected && <ProductCard recommendation={products} layout={storeLayout} notice={storeNotice} />}
        </div>
        <div className="aurora-dock">
          <button className={`aurora-round-button ${!micOn ? "is-off" : ""}`} disabled={!active} onClick={toggleMic} aria-label={micOn ? "Mute microphone" : "Unmute microphone"} title={micOn ? "Mute microphone" : "Unmute microphone"}><AssistantIcon name="microphone" /></button>
          <button className={`aurora-call-button ${active ? "is-ending" : ""}`} onClick={() => { if (active) end(); else void start(); }} disabled={!active && !personaId && !image}><span className="aurora-call-dot" />{active ? "End conversation" : "Start conversation"}</button>
          <button className="aurora-round-button" disabled={phase !== "live"} onClick={() => { if (channel.current?.readyState === "open") channel.current.send("interrupt"); }} aria-label="Interrupt assistant" title="Interrupt assistant"><AssistantIcon name="interrupt" /></button>
          <button className={`aurora-round-button ${!showSelf ? "is-off" : ""}`} disabled={!active} onClick={() => setShowSelf(value => !value)} aria-label={showSelf ? "Hide camera preview" : "Show camera preview"} title={showSelf ? "Hide camera preview" : "Show camera preview"}><AssistantIcon name="camera" /></button>
          {voiceEngines.length > 1 && <select className="aurora-voice-select" value={voiceEngine} aria-label="Voice model" title="Voice model (applies from the next reply)" onChange={event => { const value = event.target.value; setVoiceEngine(value); if (channel.current?.readyState === "open") channel.current.send(`voice:${value}`); }}>{voiceEngines.map(v => <option key={v.id} value={v.id}>{v.label}</option>)}</select>}
        </div>
        {error && <div className="aurora-error" role="alert">{error}</div>}
        {cameraError && <div className="aurora-camera-note" role="status">{cameraError}</div>}
        {!active && !personaId && !image && <button className="aurora-setup-link" onClick={() => setPanel("wizard")}>Create a new face</button>}
      </section>

      {transcriptOpen && <aside className="aurora-transcript" aria-label="Conversation transcript"><div className="aurora-transcript-head"><div><small>CONVERSATION</small><h2>Transcript</h2></div><button className="aurora-icon-button" onClick={() => setTranscriptOpen(false)} aria-label="Hide transcript"><AssistantIcon name="close" /></button></div><div className="aurora-messages" aria-live="polite">{messages.length ? messages.map((message, index) => <div key={index} className={`aurora-message ${message.who === "You" ? "is-user" : "is-assistant"}`}><small>{message.who}</small><p>{message.text}</p></div>) : <p className="aurora-empty-transcript">Your conversation will appear here.</p>}</div><div className="aurora-transcript-foot">{active ? "Live transcript" : "Start a conversation to see a transcript"}</div></aside>}
    </div>

    {panel && <><button className="aurora-backdrop" onClick={() => setPanel(null)} aria-label="Close panel" /><aside className="aurora-drawer" role="dialog" aria-modal="true" aria-label={panel === "settings" ? "Assistant settings" : "New face wizard"}>
      {panel === "settings" ? <><div className="aurora-drawer-head"><div><small>PREFERENCES</small><h2>Settings</h2></div><button className="aurora-icon-button" onClick={() => setPanel(null)} aria-label="Close settings"><AssistantIcon name="close" /></button></div>
        <div className="aurora-setting"><label htmlFor="aurora-persona">Assistant</label><select id="aurora-persona" value={uploadMode ? "upload" : personaId} disabled={active} onChange={event => { if (event.target.value === "upload") { setUploadMode(true); setPersonaId(""); } else { setUploadMode(false); setPersonaId(event.target.value); const choice = personas.find(p => p.id === event.target.value); if (choice) setLanguage(choice.language); } }}><option value="" disabled>Choose a person</option>{personas.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}<option value="upload">Upload a portrait</option></select></div>
        {uploadMode && <div className="aurora-setting"><label htmlFor="aurora-upload">Portrait image</label><input id="aurora-upload" type="file" accept="image/png,image/jpeg,image/webp" disabled={active} onChange={event => setImage(event.target.files?.[0] || null)} /></div>}
        <div className="aurora-setting"><label htmlFor="aurora-language">Conversation language</label><select id="aurora-language" value={language} disabled={active} onChange={event => setLanguage(event.target.value)}>{LANGUAGES.map(([code, name]) => <option key={code} value={code}>{name}</option>)}</select></div>
        <label className="aurora-setting aurora-setting-toggle"><span>Show my camera preview</span><input type="checkbox" checked={showSelf} onChange={event => setShowSelf(event.target.checked)} /></label>
        <button className="aurora-new-face-link" onClick={() => setPanel("wizard")}><AssistantIcon name="person" /> Create a new face</button>
        <details className="aurora-diagnostics"><summary>Connection details</summary>{rx ? <p>{rx.route} · Video {rx.codec.replace("video/", "")} · {rx.fps} fps decoded · {rx.lost} lost packets · {rx.pli} picture-loss requests · {rx.nack} retransmits · {rx.jitter} ms jitter · {rx.dropped} dropped frames</p> : <p>No active video connection.</p>}{notes.length > 0 && <ul>{notes.map((note, index) => <li key={index}>{note}</li>)}</ul>}</details>
        <p className="aurora-privacy">Your camera is only used for your local preview. The assistant receives your microphone.</p>
      </> : <><div className="aurora-drawer-head"><div><small>NEW FACE</small><h2>Create an assistant</h2></div><button className="aurora-icon-button" onClick={() => setPanel(null)} aria-label="Close face wizard"><AssistantIcon name="close" /></button></div><PersonaWizard language={language} onDone={created => { setPanel(null); setUploadMode(false); setImage(null); void loadPersonas(created.id); }} /></>}
    </aside></>}
  </main>;
}
