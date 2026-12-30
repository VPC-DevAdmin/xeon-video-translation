const words=s=>(s.toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]);
function wer(expected,actual){const a=words(expected),b=words(actual);if(!a.length)return b.length?1:0;let d=b.map((_,i)=>i+1);d.unshift(0);for(let i=1;i<=a.length;i++){const n=[i];for(let j=1;j<=b.length;j++)n[j]=Math.min(n[j-1]+1,d[j]+1,d[j-1]+(a[i-1]===b[j-1]?0:1));d=n;}return d[b.length]/a.length;}
function cadence(frames=[]){
 const steady=frames.filter(f=>f.at>=frames[0].at+2000);
 const gaps=steady.slice(1).map((f,i)=>(f.expectedDisplayTime??f.at)-(steady[i].expectedDisplayTime??steady[i].at));
 const sorted=gaps.slice().sort((a,b)=>a-b);
 const percentile=q=>sorted.length?sorted[Math.ceil(q*sorted.length)-1]:null;
 return {presentationGapP95Ms:percentile(.95),presentationGapP99Ms:percentile(.99),presentationGapMaxMs:sorted.at(-1)??null,presentationGapsOver80Ms:gaps.filter(v=>v>80).length,presentationGapsOver160Ms:gaps.filter(v=>v>160).length};
}

const pct=(values,q)=>{const v=values.filter(Number.isFinite).slice().sort((a,b)=>a-b);return v.length?v[Math.min(v.length-1,Math.max(0,Math.ceil(q*v.length)-1))]:null;};
const median=v=>pct(v,.5);
/* Browser-side benchmark figures. Directions and meaning are documented in
   docs/testing/assistant-benchmark.md; scorecard.py compares runs with them. */
function benchmark(run){
 const inbound=kind=>run.samples.map(s=>({at:s.at,...s.stats.find(x=>x.type==='inbound-rtp'&&x.kind===kind)})).filter(s=>Number.isFinite(s.packetsReceived));
 const video=inbound('video').filter(s=>s.framesDecoded>0),audio=inbound('audio');
 const span=(list,key)=>list.length>1&&Number.isFinite(list.at(-1)[key])&&Number.isFinite(list[0][key])?list.at(-1)[key]-list[0][key]:null;
 const per=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)&&b>0?a/b:null;
 const seconds=video.length>1?(video.at(-1).at-video[0].at)/1000:null;
 const b={};
 b.videoJitterBufferMs=per(1000*span(video,'jitterBufferDelay'),span(video,'jitterBufferEmittedCount'));
 b.audioJitterBufferMs=per(1000*span(audio,'jitterBufferDelay'),span(audio,'jitterBufferEmittedCount'));
 b.jitterBufferGapMs=Number.isFinite(b.videoJitterBufferMs)&&Number.isFinite(b.audioJitterBufferMs)?b.videoJitterBufferMs-b.audioJitterBufferMs:null;
 b.qpMean=per(span(video,'qpSum'),span(video,'framesDecoded'));
 b.receivedKbps=per(8*span(video,'bytesReceived')/1000,seconds);
 b.keyFrames=span(video,'keyFramesDecoded');b.nackCount=video.at(-1)?.nackCount??null;b.pliCount=video.at(-1)?.pliCount??null;
 b.audioConcealedPct=per(100*span(audio,'concealedSamples'),span(audio,'totalSamplesReceived'));
 b.audioRateAdjustPct=per(100*((span(audio,'insertedSamplesForDeceleration')??0)+(span(audio,'removedSamplesForAcceleration')??0)),span(audio,'totalSamplesReceived'));
 // Estimated playout skew between the two tracks at each 1 s sample (Chrome's sync estimate).
 const skews=run.samples.map(s=>{const v=s.stats.find(x=>x.type==='inbound-rtp'&&x.kind==='video'),a=s.stats.find(x=>x.type==='inbound-rtp'&&x.kind==='audio');return Number.isFinite(v?.estimatedPlayoutTimestamp)&&Number.isFinite(a?.estimatedPlayoutTimestamp)&&v.estimatedPlayoutTimestamp>0&&a.estimatedPlayoutTimestamp>0?a.estimatedPlayoutTimestamp-v.estimatedPlayoutTimestamp:null;}).filter(Number.isFinite);
 b.playoutSkewMs=median(skews);b.playoutSkewAbsP95Ms=pct(skews.map(Math.abs),.95);
 // Presented-frame cadence from requestVideoFrameCallback (what the viewer saw).
 const frames=(run.frames||[]).filter(f=>Number.isFinite(f.expectedDisplayTime??f.at));
 const steady=frames.filter(f=>frames.length&&f.at>=frames[0].at+2000);
 const gaps=steady.slice(1).map((f,i)=>(f.expectedDisplayTime??f.at)-(steady[i].expectedDisplayTime??steady[i].at));
 const mean=gaps.length?gaps.reduce((x,y)=>x+y,0)/gaps.length:null;
 b.frameIntervalStdMs=gaps.length>1?Math.sqrt(gaps.reduce((x,g)=>x+(g-mean)**2,0)/(gaps.length-1)):null;
 b.presentedFrameSkips=steady.slice(1).reduce((n,f,i)=>n+(Number.isFinite(f.presentedFrames)&&Number.isFinite(steady[i].presentedFrames)?Math.max(0,f.presentedFrames-steady[i].presentedFrames-1):0),0);
 const minutes=gaps.length?gaps.reduce((x,y)=>x+y,0)/60000:null;
 b.stutterPerMin=minutes?gaps.filter(g=>g>60).length/minutes:null;
 // Sync probe: tone onset minus flash presentation (positive: audio late).
 const flashes=run.flashes||[],tones=run.toneOnsets||[];
 if(run.fixture?.syncProbe){
  const offsets=flashes.map(f=>{const t=tones.map(x=>x.at-f.at).filter(d=>Math.abs(d)<600).sort((x,y)=>Math.abs(x)-Math.abs(y))[0];return t;}).filter(Number.isFinite);
  b.syncMarkersScheduled=run.syncProbe?.markers?.length??0;b.syncMarkersSeen=offsets.length;
  b.avOffsetMs=median(offsets);b.avOffsetAbsP95Ms=pct(offsets.map(Math.abs),.95);
  b.avOffsetSpreadMs=offsets.length>1?pct(offsets,.9)-pct(offsets,.1):null;b.avOffsetsMs=offsets.map(v=>Math.round(v*10)/10);
 }
 const server=run.server||{};
 b.serverFramesSkipped=server.timeline?.frames_skipped??null;
 b.loopLagP99Ms=server.timeline?.loop_lag?.p99_ms??null;b.loopLagMaxMs=server.timeline?.loop_lag?.max_ms??null;b.loopLagOver40=server.timeline?.loop_lag?.over_40ms??null;
 b.renderRatio=server.renderer?.ratio??null;b.rendererOverheadMs=server.renderer?.overhead_ms??null;
 b.rendererLookahead=server.renderer?.lookahead_samples??null;b.rendererWorldSize=server.renderer?.world_size??null;
 const stages=server.metrics?.turn_stages||[];b.turnFramesSkipped=stages.reduce((n,s)=>n+(s.frames_skipped||0),0);
 const endings=server.metrics?.reply_endings||[];b.replyEndingCutMax=endings.length?Math.max(...endings.map(e=>e.cut_delta)):null;
 b.joinDeltaMean=server.timeline?.join_delta_mean??null;
 return b;
}
function summarize(run){
 const video=run.samples.map(s=>({at:s.at,...s.stats.find(x=>x.type==='inbound-rtp'&&x.kind==='video')})).filter(s=>s.framesDecoded>0);
 const first=video[0],last=video.at(-1),steady=video.find(s=>s.at>=first.at+2000);
 const event=t=>run.events.find(e=>e.type===t),thinking=event('thinking'),reply=event('speaking');
 const micEnd=run.micActivity.filter(t=>!thinking||t<thinking.at).at(-1);
 const audio=run.audioActivity.find(t=>micEnd&&t>micEnd),replyAudio=run.audioActivity.find(t=>reply&&t>=reply.at);
 const transport=run.samples.at(-1)?.stats.find(x=>x.type==='transport'&&x.selectedCandidatePairId);
 const pair=run.samples.at(-1)?.stats.find(x=>x.id===transport?.selectedCandidatePairId);
 const candidate=run.samples.at(-1)?.stats.find(x=>x.id===pair?.localCandidateId);
 const delta=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)?a-b:null;
 const m={fps:first&&last?(last.framesDecoded-first.framesDecoded)*1000/(last.at-first.at):null,width:last?.frameWidth,height:last?.frameHeight,lost:last?.packetsLost,dropped:last?.framesDropped,freezes:last?.freezeCount,steadyFreezes:steady&&last?last.freezeCount-steady.freezeCount:null,freezeSeconds:last?.totalFreezesDuration,route:candidate?`${candidate.candidateType}/${candidate.relayProtocol||candidate.protocol}`:null,ackAudioMs:delta(audio,micEnd),replyEventMs:delta(reply?.at,micEnd),replyAudioOnsetProxyMs:delta(replyAudio,micEnd),asrMs:delta(event('transcript')?.at,thinking?.at),llmMs:delta(event('reply')?.at,event('transcript')?.at),transcript:event('transcript')?.text||'',reply:event('reply')?.text||'',turns:run.events.filter(e=>e.type==='thinking').length,jitterBufferMs:first&&last?(last.jitterBufferDelay-first.jitterBufferDelay)*1000/(last.jitterBufferEmittedCount-first.jitterBufferEmittedCount):null,stalls:run.server?.metrics?.stalls,rendererErrors:run.server?.metrics?.renderer_errors,joinDeltaMax:run.server?.timeline?.join_delta_max,stages:run.server?.metrics?.turn_stages||[]};
 Object.assign(m,cadence(run.frames));
 Object.assign(m,benchmark(run));
 const rtts=run.samples.flatMap(s=>{const id=s.stats.find(x=>x.type==='transport')?.selectedCandidatePairId;const p=s.stats.find(x=>x.id===id);return Number.isFinite(p?.currentRoundTripTime)?[p.currentRoundTripTime*1000]:[];});
 m.maxRttMs=rtts.length?Math.max(...rtts):null;
 m.decodeMsPerFrame=first&&last&&last.framesDecoded>first.framesDecoded&&Number.isFinite(last.totalDecodeTime)&&Number.isFinite(first.totalDecodeTime)?1000*(last.totalDecodeTime-first.totalDecodeTime)/(last.framesDecoded-first.framesDecoded):null;
 const heaps=run.samples.map(s=>s.heapUsedBytes).filter(Number.isFinite);
 m.browserHeapGrowthMiB=heaps.length>1?(heaps.at(-1)-heaps[0])/1048576:null; // diagnostic only; GC and retained test telemetry affect this
 const fail=[];if(run.error)fail.push(run.error);
 const gate=(ok,message)=>{if(!ok)fail.push(message);};
 m.turnTcpVerified=!!(candidate?.relayProtocol==='tcp'&&(candidate.candidateType==='relay'||(candidate.candidateType==='prflx'&&candidate.url?.startsWith('turn:')&&candidate.url.includes('transport=tcp'))));m.transportRequested=run.transport||'tcp';
 m.udpVerified=!!(candidate?.protocol==='udp'&&candidate?.relayProtocol!=='tcp'&&(m.transportRequested==='direct'?candidate?.candidateType!=='relay':candidate?.relayProtocol==='udp'&&candidate?.url?.includes('transport=udp')));
 gate(m.transportRequested==='tcp'?m.turnTcpVerified:m.udpVerified,m.transportRequested==='tcp'?'TCP relay not confirmed':'Requested UDP transport not confirmed');gate(m.fps>=24,'Decoded FPS below 24 or absent');gate(m.width>=512&&m.height>=512,'Resolution below baseline');gate(m.lost===0&&m.dropped===0,'Lost packets or dropped frames');gate(m.steadyFreezes===0,'Steady playback freeze or missing data');gate(m.stalls===0&&m.rendererErrors===0,'Renderer stall/error or missing server metrics');
 gate(!run.events.some(e=>e.type==='error'),'Assistant error event');
 if(run.requireNaturalTransitions&&run.fixture.text){
  const joins=run.server?.timeline?.join_events;
  m.blendedJoins=joins?.filter(j=>j.blend).length;
  m.thinkingEntries=joins?.filter(j=>j.to==='idle:thinking').length;
  gate(Array.isArray(joins)&&joins.length>0&&m.blendedJoins===0,'Face transition blend or missing join audit');
  gate(m.thinkingEntries>0,'No natural look-away observed');
 }

 if(run.fixture.text){
 const transcripts=run.events.filter(e=>e.type==='transcript');
 m.wer=Math.max(...transcripts.map(e=>wer(run.fixture.text,e.text)),transcripts.length?0:1);
 const expected=run.fixture.expectedTurns??1;
 m.turnLatenciesMs=run.events.filter(e=>e.type==='thinking').map((e,i,all)=>{
  const end=run.micActivity.filter(t=>t<e.at).at(-1);
  const start=run.events.find(v=>v.type==='speaking'&&v.at>=e.at&&(!all[i+1]||v.at<all[i+1].at));
  return delta(start?.at,end);
 });
 gate(transcripts.length===expected,'Missing or extra transcripts');
 gate(m.turnLatenciesMs.length===expected&&m.turnLatenciesMs.every(v=>v!==null&&v<8000),'A turn reply is missing or above 8 s');
gate(m.wer<=.15,'Input transcript WER above 15%');gate(m.turns===expected,'Unexpected admitted utterance count');gate(m.ackAudioMs!==null&&m.ackAudioMs<1500,'Acknowledgement audio missing or above 1.5 s');gate(m.replyEventMs!==null&&m.replyEventMs<8000,'Reply start missing or above 8 s');gate(run.events.some(e=>e.type==='listening'&&reply&&e.at>reply.at),'Reply did not complete');gate(!/\b(looked? (?:it|that) up|looking (?:it|that) up|new study|studies show|\d+\s*%)/i.test(m.reply),'Unsupported research claim needs review');gate(!run.events.some(e=>e.type==='speech_check'&&e.fallback),'Voice identity fallback');}
 else gate(m.turns===0&&!m.transcript&&!m.reply,'False activation on non-speech');
 if(run.fixture.syncProbe){gate(!run.syncProbe?.error,`Sync probe unavailable (${run.syncProbe?.error}); enable ASSISTANT_SYNC_PROBE=1`);gate(m.syncMarkersScheduled>0&&m.syncMarkersSeen>=m.syncMarkersScheduled-1,'Sync markers not observed in both tracks');}
 if(run.fixture.interruptAt!==undefined){
  const groups=[];
  for(const at of run.micActivity){const group=groups.at(-1);if(!group||at-group.at(-1)>1500)groups.push([at]);else group.push(at);}
  const utterances=groups.filter(g=>g.at(-1)-g[0]>200);
  let cue=utterances[1]?.[0];
  m.interruptionSignalOnset=cue??null;
  if(run.fixture.interruptionAnnotation==='constructed-prefix-v1'){
   const offset=run.fixture.interruptionSpeechOffsetSeconds;
   const valid=Number.isFinite(run.injectionAt)&&Number.isFinite(offset)&&offset>=0&&offset<=2;
   gate(valid,'Invalid annotated interruption onset');
   cue=valid?run.micActivity.find(at=>at>=run.injectionAt+offset*1000):undefined;
   m.interruptionNoisePrefixMs=offset*1000;
   gate(!run.events.some(e=>e.type==='listening'&&e.at>=run.injectionAt&&e.at<(cue??Infinity)), 'Admitted non-speech interruption prefix');
  }
  m.interruptionMicOnset=cue??null;
  gate(Number.isFinite(cue),'Second utterance onset not observed');
  const speaking=run.events.filter(e=>e.type==='speaking'&&e.at<cue).at(-1);
  const cancelled=run.events.find(e=>e.type==='listening'&&e.at>=cue);
  const endedBefore=run.events.some(e=>e.type==='listening'&&speaking&&e.at>speaking.at&&e.at<cue);
  m.interruptedDuringReply=!!speaking&&!endedBefore;
  m.bargeInAdmissionMs=delta(cancelled?.at,cue);
  const levels=run.audioLevels||[];
  let stopped=null;
  if(cancelled)for(let i=0;i<levels.length;i++){
   if(levels[i].at<cancelled.at||levels[i].at>cancelled.at+2000||levels[i].rms>.015)continue;
   const end=levels.findIndex((v,j)=>j>=i&&v.at>=levels[i].at+200);
   if(end>=0&&levels.slice(i,end+1).every(v=>v.rms<=.015)){stopped=levels[i].at;break;}
  }
  m.audioStopAfterAdmissionMs=delta(stopped,cancelled?.at);
  m.serverBargeIns=run.server?.metrics?.barge_ins??0;
  gate(m.serverBargeIns>0,'Server did not confirm speech barge-in');
  gate(m.interruptedDuringReply,'Interruption did not overlap a speaking reply; timing inconclusive');
  gate(m.bargeInAdmissionMs!==null&&m.bargeInAdmissionMs<1500,'Speech barge-in not admitted within 1.5 s');
  gate(m.audioStopAfterAdmissionMs!==null&&m.audioStopAfterAdmissionMs<300,'Old audio did not stop within 300 ms of interruption admission');
 }
 if(run.fixture.soakSeconds){
  m.observedSeconds=first&&last?(last.at-first.at)/1000:0;
  gate(m.observedSeconds>=run.fixture.soakSeconds,'Soak ended before its required duration');
  gate(m.turnLatenciesMs?.every(v=>v!==null&&v<8000),'Soak turn missing or above 8 s');
 }
 return {metrics:m,passed:fail.length===0,failures:fail,warnings:[...(m.freezes?['Startup or steady freeze recorded; inspect timing']:[]),...(m.jitterBufferMs>250?['Browser jitter buffer exceeds 250 ms']:[])],humanReviewRequired:['speaker likeness','mouth/teeth and ghosting','lip sync','prosody','factual correctness beyond narrow automated checks']};
}
module.exports={wer,summarize,cadence,benchmark,pct};
