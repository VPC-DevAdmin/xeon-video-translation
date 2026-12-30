/* Opt-in live test: uses a real browser and test microphone against the deployed app. */
const {chromium}=require('@playwright/test');
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {summarize}=require('./metrics.cjs');
const {decodeRecordingChunk,verifyRecording}=require('./recording.cjs');
const args={};for(let i=2;i<process.argv.length;i+=2)args[process.argv[i].replace(/^--/,'')]=process.argv[i+1];
for(const k of ['url','persona','fixtures','out'])if(!args[k])throw Error(`Missing --${k}`);
if(!Number.isInteger(Number(args.repeats||1))||Number(args.repeats||1)<1)throw Error('--repeats must be a positive integer');
if(!['tcp','udp','direct'].includes(args.transport||'tcp'))throw Error('Invalid --transport');
if(args.transport==='udp'&&!/^turn:[^/]+\?transport=udp$/.test(args['turn-url']||''))throw Error('UDP requires an explicit --turn-url');
const out=path.resolve(args.out);fs.mkdirSync(out,{recursive:true});
const fixtures=JSON.parse(fs.readFileSync(args.fixtures));
const cases=(args.cases||'voice,quiet,noise,noisy-voice').split(',');
const results=[];
(async()=>{
runs: for(let repeat=0;repeat<Number(args.repeats||1);repeat++)for(const name of cases){
 const fixture=fixtures[name];if(!fixture)throw Error(`Unknown fixture ${name}`);
 const label=`${name}-${repeat+1}`,dir=path.join(out,label);fs.mkdirSync(dir,{recursive:true});
 const browser=await chromium.launch({headless:true,args:['--autoplay-policy=no-user-gesture-required','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',`--use-file-for-fake-audio-capture=${fixture.wav}%noloop`]});
 const page=await browser.newPage();let session,busy=false;let run={httpErrors:[],requireNaturalTransitions:args['natural-transitions']==='true',transport:args.transport||'tcp',name,repeat,fixture,samples:[],events:[],micActivity:[],audioActivity:[],startedAt:new Date().toISOString(),browserVersion:browser.version(),fixtureSha256:crypto.createHash('sha256').update(fs.readFileSync(fixture.wav)).digest('hex'),interruptionSha256:fixture.interruptionWav?crypto.createHash('sha256').update(fs.readFileSync(fixture.interruptionWav)).digest('hex'):null,revision:args.revision||'unspecified'};
 // Keep the session ID even when navigation/negotiation fails; always await DELETE.
 page.on('response',async r=>{if(r.status()===429){busy=true;run.httpErrors.push({status:429,path:new URL(r.url()).pathname});}if(r.request().method()==='POST'&&new URL(r.url()).pathname==='/ingest/assistant/sessions'&&r.ok()){try{session=(await r.json()).session_id;}catch{}}});
 await page.addInitScript(({interruptionAudio,interruptDelay,transport,turnUrl,bufferMs,syncProbe})=>{
  window.probe={events:[],peers:[],micActivity:[],audioActivity:[],contexts:[],frames:[],audioLevels:[],flashes:[],toneOnsets:[]};
  // Sync probe, audio side: sample-accurate tone onsets from an AudioWorklet on the received track,
  // mapped to the page clock at the output timestamp (the same clock as video expectedDisplayTime).
  const onsetWorklet="class P extends AudioWorkletProcessor{constructor(){super();this.on=false;}process(i){const c=i[0]&&i[0][0];if(c){let s=0;for(const x of c)s+=x*x;const r=Math.sqrt(s/c.length);if(!this.on&&r>.08){this.on=true;this.port.postMessage({t:currentTime,r});}else if(this.on&&r<.01)this.on=false;}return true;}}registerProcessor('onset',P);";
  async function toneOnsets(stream){const ac=new AudioContext();window.probe.contexts.push(ac);await ac.resume();await ac.audioWorklet.addModule(URL.createObjectURL(new Blob([onsetWorklet],{type:'application/javascript'})));const node=new AudioWorkletNode(ac,'onset'),mute=ac.createGain();mute.gain.value=0;ac.createMediaStreamSource(stream).connect(node);node.connect(mute).connect(ac.destination);node.port.onmessage=e=>{const ts=ac.getOutputTimestamp();window.probe.toneOnsets.push({at:performance.timeOrigin+ts.performanceTime+(e.data.t-ts.contextTime)*1000,rms:e.data.r});};}
  function monitor(stream,key){const ac=new AudioContext();window.probe.contexts.push(ac);void ac.resume();const source=ac.createMediaStreamSource(stream),analyser=ac.createAnalyser();analyser.fftSize=1024;source.connect(analyser);const data=new Float32Array(1024);const timer=setInterval(()=>{if(stream.getAudioTracks().every(t=>t.readyState==='ended')){clearInterval(timer);void ac.close();return;}analyser.getFloatTimeDomainData(data);let sum=0;for(const x of data)sum+=x*x;const rms=Math.sqrt(sum/data.length);if(key==='audioActivity')window.probe.audioLevels.push({at:Date.now(),rms});if(rms>.015)window.probe[key].push(Date.now());},20);}
  const gum=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);navigator.mediaDevices.getUserMedia=async c=>{
   const s=await gum(c);window.probe.captureAt=Date.now();let microphone=s;
   if(interruptionAudio){
    // Event-driven fixture injection after Chromium's microphone processing.
    // This tests the server/transport barge-in path, not acoustic echo cancellation.
    const ac=new AudioContext();window.probe.contexts.push(ac);await ac.resume();
    const destination=ac.createMediaStreamDestination();ac.createMediaStreamSource(s).connect(destination);
    const bytes=Uint8Array.from(atob(interruptionAudio),c=>c.charCodeAt(0));const buffer=await ac.decodeAudioData(bytes.buffer);
    microphone=new MediaStream([...destination.stream.getAudioTracks(),...s.getVideoTracks()]);
    microphone.getAudioTracks()[0].addEventListener('ended',()=>{s.getTracks().forEach(t=>t.stop());void ac.close();});
    window.probe.injectInterruption=()=>{if(window.probe.injectionAt)return;const source=ac.createBufferSource();source.buffer=buffer;source.connect(destination);source.start(ac.currentTime+interruptDelay);window.probe.injectionAt=Date.now()+interruptDelay*1000;};
   }
   monitor(microphone,'micActivity');return microphone;
  };
  const PC=window.RTCPeerConnection;
  window.RTCPeerConnection=class extends PC{constructor(c){if(transport==='udp'||transport==='tcp')c={...c,iceTransportPolicy:'relay',iceServers:c.iceServers.filter(s=>s.credential).map(s=>({...s,urls:[turnUrl]}))};if(transport==='direct')c={...c,iceTransportPolicy:'all',iceServers:[]};super(c);window.probe.peers.push(this);this.addEventListener('track',e=>{if(bufferMs!==null&&'jitterBufferTarget' in e.receiver)e.receiver.jitterBufferTarget=bufferMs;if(e.track.kind==='audio'){monitor(new MediaStream([e.track]),'audioActivity');if(syncProbe)void toneOnsets(new MediaStream([e.track]));}});}createDataChannel(...a){const d=super.createDataChannel(...a);d.addEventListener('message',e=>{try{const event=JSON.parse(e.data);window.probe.events.push({at:Date.now(),...event});if(event.type==='speaking')window.probe.injectInterruption?.();}catch{}});return d;}};
 },{syncProbe:!!fixture.syncProbe,bufferMs:args['buffer-ms']===undefined||args['buffer-ms']===''?null:Number(args['buffer-ms']),transport:args.transport||'tcp',turnUrl:args['turn-url']||(args.transport==='udp'?null:'turn:127.0.0.1:3479?transport=tcp'),interruptionAudio:fixture.interruptionWav?fs.readFileSync(fixture.interruptionWav).toString('base64'):null,interruptDelay:fixture.interruptAfterReplySeconds??.8});
 try{
  const warmDeadline=Date.now()+120000;
  while(true){
   const health=await page.request.get(args.url+'/api/health');
   if(!health.ok())throw Error(`Health HTTP ${health.status()}`);
   run.health=await health.json();
   if(run.health.warmup?.status==='done'&&run.health.warmup.avatar_inference_ready)break;
   if(Date.now()>warmDeadline)throw Error('Warm-up did not complete; refusing a misleading warm latency result');
   await page.waitForTimeout(1000);
  }
  if(args['buffer-ms']!==undefined&&args['buffer-ms']!=='')await page.route('**/config',async route=>{const response=await route.fetch();const body=await response.json();await route.fulfill({response,json:{...body,assistantJitterBufferTargetMs:Number(args['buffer-ms'])}});});run.bufferMs=args['buffer-ms']||null;await page.goto(args.url+'/assistant');await page.getByRole('button',{name:'Open settings',exact:true}).click();await page.getByLabel('Assistant',{exact:true}).selectOption(args.persona);await page.getByRole('button',{name:'Close settings',exact:true}).click();if(args['voice-engine'])await page.getByLabel('Voice model',{exact:true}).selectOption(args['voice-engine']);run.voiceEngine=args['voice-engine']||null;await page.getByRole('button',{name:'Start conversation',exact:true}).click();
  await page.waitForFunction(()=>window.probe.peers[0]?.connectionState==='connected'||document.querySelector('.aurora-error')?.textContent,null,{timeout:30000});
  if(!await page.evaluate(()=>window.probe.peers[0]?.connectionState==='connected'))throw Error(await page.locator('.aurora-error').innerText());
  const timing=await page.evaluate(()=>({captureAt:window.probe.captureAt,now:Date.now()}));
  if(fixture.text&&timing.now-timing.captureAt>=fixture.speechStart*1000)throw Error('Connection consumed fixture lead-in; rerun cold-start case with longer lead');
  await page.evaluate(()=>{const v=document.querySelector('video[aria-label="Assistant video"]');if(v?.requestVideoFrameCallback){const tick=(now,m)=>{window.probe.frames.push({at:Date.now(),now,mediaTime:m.mediaTime,presentedFrames:m.presentedFrames,expectedDisplayTime:m.expectedDisplayTime,presentationTime:m.presentationTime,processingDuration:m.processingDuration,captureTime:m.captureTime,receiveTime:m.receiveTime,rtpTimestamp:m.rtpTimestamp});v.requestVideoFrameCallback(tick);};v.requestVideoFrameCallback(tick);}});
  // Sync probe, video side: presentation time of each dark-to-white corner transition.
  if(fixture.syncProbe)await page.evaluate(()=>{const v=document.querySelector('video[aria-label="Assistant video"]');const c=document.createElement('canvas');c.width=c.height=4;const g=c.getContext('2d',{willReadFrequently:true});let dark=false;const tick=(now,m)=>{const side=Math.max(4,Math.floor(v.videoWidth/8*.6));g.drawImage(v,0,0,side,side,0,0,4,4);const d=g.getImageData(0,0,4,4).data;let y=0;for(let i=0;i<d.length;i+=4)y+=.299*d[i]+.587*d[i+1]+.114*d[i+2];y/=16;if(y<60)dark=true;else if(y>200&&dark){dark=false;window.probe.flashes.push({at:performance.timeOrigin+m.expectedDisplayTime,presentedFrames:m.presentedFrames});}v.requestVideoFrameCallback(tick);};v.requestVideoFrameCallback(tick);});
  if(fixture.syncProbe&&session){await page.waitForTimeout(3000);const r=await page.request.post(`${args.url}/ingest/assistant/sessions/${session}/sync-probe`,{data:fixture.syncProbe});run.syncProbe=r.ok()?await r.json():{error:`HTTP ${r.status()}`};}
  if(args.record==='true')fs.writeFileSync(path.join(dir,'received.webm'),Buffer.alloc(0));
  await page.exposeFunction('__appendRecordingChunk', data=>fs.appendFileSync(path.join(dir,'received.webm'),decodeRecordingChunk(data)));
  if(args.record==='true')await page.evaluate(()=>{const v=document.querySelector('video[aria-label="Assistant video"]');window.probe.recordWrites=Promise.resolve();window.probe.recordingAt=Date.now();const r=window.probe.recorder=new MediaRecorder(v.srcObject);r.ondataavailable=e=>{if(e.data.size)window.probe.recordWrites=window.probe.recordWrites.then(async()=>{const data=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(e.data);});await window.__appendRecordingChunk(data);});};r.start(1000);});
  const deadline=Date.now()+fixture.timeout*1000;
  while(Date.now()<deadline){
   const sample=await page.evaluate(async()=>{let stats=[];(await window.probe.peers[0].getStats()).forEach(s=>{if(['inbound-rtp','outbound-rtp','media-source','media-playout','transport','candidate-pair','local-candidate','codec'].includes(s.type))stats.push(s);});return {at:Date.now(),heapUsedBytes:performance.memory?.usedJSHeapSize,stats,completed:window.probe.events.find(e=>e.type==='listening'&&window.probe.events.some(s=>s.type==='speaking'&&s.at<e.at))?.at};});run.samples.push(sample);
   if(run.samples.length%30===0)console.log(JSON.stringify({progress:name,seconds:run.samples.length,completed:!!sample.completed}));
   if(!fixture.sustained&&fixture.text&&sample.completed&&Date.now()-sample.completed>4000)break;
   await page.waitForTimeout(1000);
  }
  if(session){const r=await page.request.get(`${args.url}/ingest/assistant/sessions/${session}`);if(!r.ok())throw Error(`Status HTTP ${r.status()}`);run.server=await r.json();}
  await page.screenshot({path:path.join(dir,'playback.png')});
 }catch(e){run.error=String(e);}
 finally{
  try{Object.assign(run,await page.evaluate(()=>({events:window.probe.events,micActivity:window.probe.micActivity,audioActivity:window.probe.audioActivity,frames:window.probe.frames,audioLevels:window.probe.audioLevels,captureAt:window.probe.captureAt,recordingAt:window.probe.recordingAt,injectionAt:window.probe.injectionAt,flashes:window.probe.flashes,toneOnsets:window.probe.toneOnsets})));}catch{}
  if(args.record==='true')try{await page.evaluate(async()=>{const p=window.probe;if(!p.recorder)throw Error('Recorder did not start');await new Promise(resolve=>{p.recorder.onstop=resolve;p.recorder.stop();});await p.recordWrites;});verifyRecording(path.join(dir,'received.webm'));}catch(e){run.error=[run.error,`Recording failed: ${e}`].filter(Boolean).join("; ");}
  if(session)try{const r=await page.request.delete(`${args.url}/ingest/assistant/sessions/${session}`);if(!r.ok())run.error=[run.error,`Session cleanup HTTP ${r.status()}`].filter(Boolean).join("; ");}catch(e){run.error=[run.error,`Cleanup failed: ${e}`].filter(Boolean).join("; ");}
  await browser.close();
  const summary=summarize(run);fs.writeFileSync(path.join(dir,'raw.json'),JSON.stringify(run,null,2));fs.writeFileSync(path.join(dir,'summary.json'),JSON.stringify(summary,null,2));results.push({name,repeat,...summary});fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify(results,null,2));console.log(JSON.stringify({name,repeat,...summary}));
 }
 if(busy)break runs;
}
process.exitCode=results.length&&results.every(r=>r.passed)?0:1;
})().catch(e=>{console.error(e);process.exitCode=1;});
