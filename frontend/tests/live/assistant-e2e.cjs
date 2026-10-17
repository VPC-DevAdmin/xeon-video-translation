/* Opt-in live test: uses a real browser and test microphone against the deployed app. */
const {chromium}=require('@playwright/test');
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {summarize}=require('./metrics.cjs');
const args={};for(let i=2;i<process.argv.length;i+=2)args[process.argv[i].replace(/^--/,'')]=process.argv[i+1];
for(const k of ['url','persona','fixtures','out'])if(!args[k])throw Error(`Missing --${k}`);
if(!Number.isInteger(Number(args.repeats||1))||Number(args.repeats||1)<1)throw Error('--repeats must be a positive integer');
const out=path.resolve(args.out);fs.mkdirSync(out,{recursive:true});
const fixtures=JSON.parse(fs.readFileSync(args.fixtures));
const cases=(args.cases||'voice,quiet,noise,noisy-voice').split(',');
const results=[];
(async()=>{
runs: for(let repeat=0;repeat<Number(args.repeats||1);repeat++)for(const name of cases){
 const fixture=fixtures[name];if(!fixture)throw Error(`Unknown fixture ${name}`);
 const label=`${name}-${repeat+1}`,dir=path.join(out,label);fs.mkdirSync(dir,{recursive:true});
 const browser=await chromium.launch({headless:true,args:['--autoplay-policy=no-user-gesture-required','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',`--use-file-for-fake-audio-capture=${fixture.wav}%noloop`]});
 const page=await browser.newPage();let session,busy=false;let run={name,repeat,fixture,samples:[],events:[],micActivity:[],audioActivity:[],startedAt:new Date().toISOString(),browserVersion:browser.version(),fixtureSha256:crypto.createHash('sha256').update(fs.readFileSync(fixture.wav)).digest('hex'),revision:args.revision||'unspecified'};
 // Keep the session ID even when navigation/negotiation fails; always await DELETE.
 page.on('response',async r=>{if(r.status()===429)busy=true;if(r.request().method()==='POST'&&new URL(r.url()).pathname==='/ingest/assistant/sessions'&&r.ok()){try{session=(await r.json()).session_id;}catch{}}});
 await page.addInitScript(()=>{
  window.probe={events:[],peers:[],micActivity:[],audioActivity:[],contexts:[],frames:[]};
  function monitor(stream,key){const ac=new AudioContext();window.probe.contexts.push(ac);void ac.resume();const source=ac.createMediaStreamSource(stream),analyser=ac.createAnalyser();analyser.fftSize=1024;source.connect(analyser);const data=new Float32Array(1024);const timer=setInterval(()=>{if(stream.getAudioTracks().every(t=>t.readyState==='ended')){clearInterval(timer);void ac.close();return;}analyser.getFloatTimeDomainData(data);let sum=0;for(const x of data)sum+=x*x;if(Math.sqrt(sum/data.length)>.015)window.probe[key].push(Date.now());},20);}
  const gum=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);navigator.mediaDevices.getUserMedia=async c=>{const s=await gum(c);window.probe.captureAt=Date.now();monitor(s,'micActivity');return s;};
  const PC=window.RTCPeerConnection;
  window.RTCPeerConnection=class extends PC{constructor(c){super(c);window.probe.peers.push(this);this.addEventListener('track',e=>{if(e.track.kind==='audio')monitor(new MediaStream([e.track]),'audioActivity');});}createDataChannel(...a){const d=super.createDataChannel(...a);d.addEventListener('message',e=>{try{window.probe.events.push({at:Date.now(),...JSON.parse(e.data)});}catch{}});return d;}};
 });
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
  await page.goto(args.url+'/assistant');await page.getByRole('button',{name:'Open settings',exact:true}).click();await page.getByLabel('Assistant',{exact:true}).selectOption(args.persona);await page.getByRole('button',{name:'Close settings',exact:true}).click();await page.getByRole('button',{name:'Start conversation',exact:true}).click();
  await page.waitForFunction(()=>window.probe.peers[0]?.connectionState==='connected'||document.querySelector('.aurora-error')?.textContent,null,{timeout:30000});
  if(!await page.evaluate(()=>window.probe.peers[0]?.connectionState==='connected'))throw Error(await page.locator('.aurora-error').innerText());
  const timing=await page.evaluate(()=>({captureAt:window.probe.captureAt,now:Date.now()}));
  if(fixture.text&&timing.now-timing.captureAt>=fixture.speechStart*1000)throw Error('Connection consumed fixture lead-in; rerun cold-start case with longer lead');
  await page.evaluate(()=>{const v=document.querySelector('video[aria-label="Assistant video"]');if(v?.requestVideoFrameCallback){const tick=(now,m)=>{window.probe.frames.push({at:Date.now(),mediaTime:m.mediaTime,presentedFrames:m.presentedFrames});v.requestVideoFrameCallback(tick);};v.requestVideoFrameCallback(tick);}});
  if(args.record==='true')await page.evaluate(()=>{const v=document.querySelector('video[aria-label="Assistant video"]');window.probe.chunks=[];const r=window.probe.recorder=new MediaRecorder(v.srcObject);r.ondataavailable=e=>{if(e.data.size)window.probe.chunks.push(e.data);};r.start(1000);});
  const deadline=Date.now()+fixture.timeout*1000;
  while(Date.now()<deadline){
   const sample=await page.evaluate(async()=>{let stats=[];(await window.probe.peers[0].getStats()).forEach(s=>{if(['inbound-rtp','outbound-rtp','media-source','transport','candidate-pair','local-candidate','codec'].includes(s.type))stats.push(s);});return {at:Date.now(),stats,completed:window.probe.events.find(e=>e.type==='listening'&&window.probe.events.some(s=>s.type==='speaking'&&s.at<e.at))?.at};});run.samples.push(sample);
   if(fixture.text&&sample.completed&&Date.now()-sample.completed>4000)break;
   await page.waitForTimeout(1000);
  }
  if(session){const r=await page.request.get(`${args.url}/ingest/assistant/sessions/${session}`);if(!r.ok())throw Error(`Status HTTP ${r.status()}`);run.server=await r.json();}
  await page.screenshot({path:path.join(dir,'playback.png')});
 }catch(e){run.error=String(e);}
 finally{
  try{Object.assign(run,await page.evaluate(()=>({events:window.probe.events,micActivity:window.probe.micActivity,audioActivity:window.probe.audioActivity,frames:window.probe.frames})));}catch{}
  if(args.record==='true')try{const data=await page.evaluate(async()=>{const p=window.probe;if(!p.recorder)return null;await new Promise(resolve=>{p.recorder.onstop=resolve;p.recorder.stop();});return Array.from(new Uint8Array(await new Blob(p.chunks).arrayBuffer()));});if(data)fs.writeFileSync(path.join(dir,'received.webm'),Buffer.from(data));}catch(e){run.recordingError=String(e);}
  if(session)try{const r=await page.request.delete(`${args.url}/ingest/assistant/sessions/${session}`);if(!r.ok())run.error=`Session cleanup HTTP ${r.status()}`;}catch(e){run.error=`Cleanup failed: ${e}`;}
  await browser.close();
  const summary=summarize(run);fs.writeFileSync(path.join(dir,'raw.json'),JSON.stringify(run,null,2));fs.writeFileSync(path.join(dir,'summary.json'),JSON.stringify(summary,null,2));results.push({name,repeat,...summary});fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify(results,null,2));console.log(JSON.stringify({name,repeat,...summary}));
 }
 if(busy)break runs;
}
process.exitCode=results.length&&results.every(r=>r.passed)?0:1;
})().catch(e=>{console.error(e);process.exitCode=1;});
