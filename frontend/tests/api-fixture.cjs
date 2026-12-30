// Deterministic HTTP fixture for browser/proxy contracts. No model output claims.
const http=require('node:http');
let revisions=[],submissions=[],stopCalls=0,timingQuality=false,streamJob=null;
const clients=new Set();
const emit=(name,data)=>{for(const client of clients)client.write(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`);};
const original={job_id:'a'.repeat(32),status:'failed',input_filename:'sample.mp4',target_language:'es',options:{},created_at:'2026-10-03T00:00:00Z',stages:[],error:'Speech exceeded its slot.'};
const revised={...original,job_id:'b'.repeat(32),status:'queued',parent_job_id:original.job_id,error:null};
function current(){return streamJob || (timingQuality?{...original,status:'completed',mode:'quality',tts_backend:'moss',lipsync_backend:'tbdub',error:null,
 stages:[{name:'lipsync',status:'done',output:{streaming:{quality_report:{audited_frames:25,source_mouth_percent:0,
 speech_lines:1,sped_up_lines:0,duration_adapted_lines:1,early_finish_lines:0,
 spoken_timing_checked_lines:1,spoken_timing_failed_lines:0,spoken_timing_retries:2,automatic_quality_checked_lines:1,automatic_quality_failed_lines:0,automatic_quality_review_lines:0,automatic_quality_retries:1}}}},
 {name:'mux',status:'done',output:{delivery_review:{video:{frames:25},content_failed_lines:0,timing_checked_lines:1,timing_failed_lines:0,automatic_quality_checked_lines:1,automatic_quality_failed_lines:0}}}]}:original);}
http.createServer(async(req,res)=>{
 let raw='';for await(const chunk of req)raw+=chunk;
 const path=req.url.split('?')[0];
 const send=(value,status=200)=>{res.writeHead(status,{'Content-Type':'application/json'});res.end(JSON.stringify(value));};
 if(path==='/__reset'){revisions=[];submissions=[];stopCalls=0;timingQuality=false;streamJob=null;for(const client of clients)client.end();clients.clear();return send({});}
 if(path==='/__stream_begin'){streamJob={...original,status:'running',mode:'quality',error:null,current_stage:'translate',source_duration_seconds:120,stages:[{name:'translate',status:'running',progress:null},{name:'lipsync',status:'pending'},{name:'mux',status:'pending'}]};return send({});}
 if(path==='/__stream_update'){const data=JSON.parse(raw);if(data.job)streamJob={...streamJob,...data.job};if(data.event)emit(data.event,data.data || {});return send({clients:clients.size});}
 if(path.endsWith('/events')){res.writeHead(200,{'Content-Type':'text/event-stream','Cache-Control':'no-cache'});res.flushHeaders();clients.add(res);res.write(`event: snapshot\ndata: ${JSON.stringify(current())}\n\n`);res.on('close',()=>clients.delete(res));return;}
 if(path==='/__timing_quality'){timingQuality=true;return send({});}
 if(path==='/__requests')return send({revisions,submissions,stopCalls,streamClients:clients.size});
 if(path==='/auth/whoami')return send({owner:'test'});
 if(path==='/jobs'&&req.method==='POST'){submissions.push(raw);return send({job_id:original.job_id,status:'queued'});}
 if(path==='/jobs')return send({jobs:[current(),...(revisions.length?[revised]:[])]});
 if(path==='/speech/voices')return send({voices:['Voice A','Voice B'],languages:['es','en']});
 if(path.endsWith('/revise')){revisions.push(JSON.parse(raw));return send({job_id:revised.job_id},201);}
 if(path.endsWith('/cancel'))return send({status:'cancelling'});
 if(path==='/config')return send({iceServers:[],maxSeconds:120});
 if(path.endsWith('/offer'))return send({sdp:'fixture-sdp',type:'answer'});
 if(path.endsWith('/stop'))return ++stopCalls===1?send({detail:'Temporary upstream failure'},503):send({job_id:original.job_id});
 if(path.startsWith('/sessions/'))return send({seconds:3,caption:'Provisional words',status:'recording'});
 if(path.endsWith('/stream')){res.writeHead(200,{'Content-Type':'text/event-stream'});return res.end('event: stream_end\ndata: {}\n\n');}
 if(path.endsWith('/artifacts'))return send({artifacts:[{name:'input.mp4'}]});
 if(path.endsWith('translation.json')||path.endsWith('transcript.json'))return send({segments:[{start:0,end:1,text:'Hola',speaker:'speaker_1'}]});
 if(path.includes('/artifacts/') && process.env.PLAYBACK_FIXTURE_DIR){
  const fs=require('node:fs'),file=require('node:path').join(process.env.PLAYBACK_FIXTURE_DIR,require('node:path').basename(path));
  if(fs.existsSync(file)){res.writeHead(200,{'Content-Type':file.endsWith('.m3u8')?'application/vnd.apple.mpegurl':file.endsWith('.ts')?'video/mp2t':'video/mp4'});return fs.createReadStream(file).pipe(res);}
 }
 if(path.endsWith('/input.mp4')){res.writeHead(200,{'Content-Type':'video/mp4'});return res.end();}
 if(req.method==='DELETE')return send({status:'deleted'});
 if(path.startsWith('/jobs/'))return send(path.includes(revised.job_id)?revised:current());
 send({detail:'fixture route missing'},404);
}).listen(18088,'127.0.0.1');
