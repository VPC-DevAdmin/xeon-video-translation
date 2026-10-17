const words=s=>(s.toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]);
function wer(expected,actual){const a=words(expected),b=words(actual);if(!a.length)return b.length?1:0;let d=b.map((_,i)=>i+1);d.unshift(0);for(let i=1;i<=a.length;i++){const n=[i];for(let j=1;j<=b.length;j++)n[j]=Math.min(n[j-1]+1,d[j]+1,d[j-1]+(a[i-1]===b[j-1]?0:1));d=n;}return d[b.length]/a.length;}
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
 const fail=[];if(run.error)fail.push(run.error);
 const gate=(ok,message)=>{if(!ok)fail.push(message);};
 gate(m.route==='relay/tcp','TCP relay not confirmed');gate(m.fps>=24,'Decoded FPS below 24 or absent');gate(m.width>=512&&m.height>=512,'Resolution below baseline');gate(m.lost===0&&m.dropped===0,'Lost packets or dropped frames');gate(m.steadyFreezes===0,'Steady playback freeze or missing data');gate(m.stalls===0&&m.rendererErrors===0,'Renderer stall/error or missing server metrics');
 gate(!run.events.some(e=>e.type==='error'),'Assistant error event');
 if(run.fixture.text){m.wer=wer(run.fixture.text,m.transcript);gate(m.wer<=.15,'Input transcript WER above 15%');gate(m.turns===1,'Expected one admitted utterance');gate(m.ackAudioMs!==null&&m.ackAudioMs<1500,'Acknowledgement audio missing or above 1.5 s');gate(m.replyEventMs!==null&&m.replyEventMs<8000,'Reply start missing or above 8 s');gate(run.events.some(e=>e.type==='listening'&&reply&&e.at>reply.at),'Reply did not complete');gate(!/\b(looked? (?:it|that) up|looking (?:it|that) up|new study|studies show|\d+\s*%)/i.test(m.reply),'Unsupported research claim needs review');gate(!run.events.some(e=>e.type==='speech_check'&&e.fallback),'Voice identity fallback');}
 else gate(m.turns===0&&!m.transcript&&!m.reply,'False activation on non-speech');
 return {metrics:m,passed:fail.length===0,failures:fail,warnings:[...(m.freezes?['Startup or steady freeze recorded; inspect timing']:[]),...(m.jitterBufferMs>250?['Browser jitter buffer exceeds 250 ms']:[])],humanReviewRequired:['speaker likeness','mouth/teeth and ghosting','lip sync','prosody','factual correctness beyond narrow automated checks']};
}
module.exports={wer,summarize};
