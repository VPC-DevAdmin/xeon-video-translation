const {test}=require('node:test');const assert=require('node:assert/strict');const {wer,summarize}=require('./metrics.cjs');
test('WER includes insertions, deletions and punctuation normalization',()=>{assert.equal(wer('Good morning!','good morning'),0);assert.equal(wer('one two','one two two'),.5);assert.equal(wer('one two','one'),.5);});
test('Missing telemetry cannot pass',()=>{const r=summarize({samples:[],events:[],micActivity:[],audioActivity:[],fixture:{text:'hello'}});assert.equal(r.passed,false);assert(r.failures.includes('TCP relay not confirmed'));assert(r.failures.includes('Reply start missing or above 8 s'));});
test('Silence with a triggered turn fails even without transcript',()=>{const r=summarize({samples:[],events:[{type:'thinking',at:100}],micActivity:[],audioActivity:[],fixture:{text:''}});assert(r.failures.includes('False activation on non-speech'));});
test('Clean silence passes; later freezes fail while startup stays visible',()=>{
 const sample=(at,frames,freezes)=>({at,stats:[{type:'inbound-rtp',kind:'video',framesDecoded:frames,frameWidth:512,frameHeight:512,packetsLost:0,framesDropped:0,freezeCount:freezes,totalFreezesDuration:freezes*.3,jitterBufferDelay:frames*.1,jitterBufferEmittedCount:frames},{type:'transport',selectedCandidatePairId:'pair'},{id:'pair',localCandidateId:'local'},{id:'local',candidateType:'relay',relayProtocol:'tcp'}]});
 const run={samples:[sample(0,1,1),sample(2000,51,1),sample(4000,101,1)],events:[],micActivity:[],audioActivity:[],fixture:{text:''},server:{metrics:{stalls:0,renderer_errors:0}}};
 assert.equal(summarize(run).passed,true);assert(summarize(run).warnings.length);run.samples[2]=sample(4000,101,2);assert.equal(summarize(run).passed,false);
});
test('TURN peer-reflexive route needs TCP relay and a TURN URL',()=>{
 const run={samples:[{at:0,stats:[{type:'transport',selectedCandidatePairId:'p'},{id:'p',localCandidateId:'c'},{id:'c',candidateType:'prflx',relayProtocol:'tcp',url:'turn:127.0.0.1:3479?transport=tcp'}]}],events:[],micActivity:[],audioActivity:[],fixture:{text:''}};
 assert.equal(summarize(run).metrics.turnTcpVerified,true);
 delete run.samples[0].stats[2].url;
 assert.equal(summarize(run).metrics.turnTcpVerified,false);
});
test('Barge-in is timed from observed speech, not the fake microphone clock',()=>{
 const run={samples:[],events:[{type:'thinking',at:2000},{type:'speaking',at:3000},{type:'listening',at:6100}],micActivity:[1000,1300,5000,5300],audioActivity:[],audioLevels:Array.from({length:15},(_,i)=>({at:6120+i*20,rms:0})),captureAt:0,fixture:{text:'hello',interruptAt:22.5}};
 const m=summarize(run).metrics;
 assert.equal(m.interruptionMicOnset,5000);assert.equal(m.interruptedDuringReply,true);assert.equal(m.bargeInAdmissionMs,1100);assert.equal(m.audioStopAfterAdmissionMs,20);
 run.events.splice(2,0,{type:'listening',at:4000});assert.equal(summarize(run).metrics.interruptedDuringReply,false);
});
test('Slow second turn cannot be hidden by a fast first turn',()=>{
 const run={samples:[],events:[{type:'thinking',at:2000},{type:'speaking',at:3000},{type:'thinking',at:6000},{type:'speaking',at:15000}],micActivity:[1000,5000],audioActivity:[],fixture:{text:'hello',expectedTurns:2}};
 assert(summarize(run).failures.includes('A turn reply is missing or above 8 s'));
});
test('Overlap alone cannot certify a real barge-in',()=>{
 const run={samples:[],events:[{type:'speaking',at:3000},{type:'listening',at:6100}],micActivity:[1000,1300,5000,5300],audioActivity:[],audioLevels:[],fixture:{text:'hello',interruptAt:21}};
 assert(summarize(run).failures.includes('Server did not confirm speech barge-in'));
 run.server={metrics:{barge_ins:1}};
 assert(!summarize(run).failures.includes('Server did not confirm speech barge-in'));
});

test('UDP comparison cannot silently use TCP',()=>{
 const c={id:'c',candidateType:'relay',protocol:'udp',relayProtocol:'tcp',url:'turn:host:3478?transport=tcp'};
 const run={transport:'udp',samples:[{at:0,stats:[{type:'transport',selectedCandidatePairId:'p'},{id:'p',localCandidateId:'c'},c]}],events:[],micActivity:[],audioActivity:[],fixture:{text:''}};
 assert.equal(summarize(run).metrics.udpVerified,false);
 c.relayProtocol='udp';c.url='turn:host:3478?transport=udp';assert.equal(summarize(run).metrics.udpVerified,true);
 delete c.url;assert.equal(summarize(run).metrics.udpVerified,false);
});
test('Transition qualification requires an audited look-away without blends',()=>{
 const run={requireNaturalTransitions:true,samples:[],events:[],micActivity:[],audioActivity:[],fixture:{text:'hello'},server:{timeline:{join_events:[{to:'idle:front',blend:false}]}}};
 assert(summarize(run).failures.includes('No natural look-away observed'));
 run.server.timeline.join_events.push({to:'idle:thinking',blend:false});
 assert(!summarize(run).failures.includes('No natural look-away observed'));
 run.server.timeline.join_events[0].blend=true;
 assert(summarize(run).failures.includes('Face transition blend or missing join audit'));
});

test('Constructed noise prefix is checked separately from observed speech latency',()=>{
 const run={samples:[],events:[{type:'speaking',at:3000},{type:'listening',at:6900}],micActivity:[1000,1300,5000,5300,5900,6200],audioActivity:[],audioLevels:[],injectionAt:5000,fixture:{text:'hello',interruptAt:0,interruptionAnnotation:'constructed-prefix-v1',interruptionSpeechOffsetSeconds:.9}};
 let r=summarize(run);assert.equal(r.metrics.interruptionMicOnset,5900);assert.equal(r.metrics.bargeInAdmissionMs,1000);
 assert(!r.failures.includes('Admitted non-speech interruption prefix'));
 run.events.splice(1,0,{type:'listening',at:5500});
 assert(summarize(run).failures.includes('Admitted non-speech interruption prefix'));
 delete run.injectionAt;assert(summarize(run).failures.includes('Invalid annotated interruption onset'));
});

 test('Cadence exposes stalls hidden by average decoded FPS',()=>{
 const {cadence}=require('./metrics.cjs');
 const frames=Array.from({length:100},(_,i)=>({at:i*40,expectedDisplayTime:i*40}));
 frames[80].expectedDisplayTime+=200;
 const m=cadence(frames);assert.equal(m.presentationGapMaxMs,240);assert.equal(m.presentationGapsOver160Ms,1);
 assert.equal(cadence([]).presentationGapMaxMs,null);
 });

test('Benchmark pairs sync markers and reports offset, cadence and encoder quality',()=>{
 const {benchmark}=require('./metrics.cjs');
 const stat=(at,kind,v)=>({type:'inbound-rtp',kind,...v});
 const sample=(at,i)=>({at,stats:[stat(at,'video',{packetsReceived:i*30,framesDecoded:1+i*25,qpSum:i*25*30,bytesReceived:i*250000,jitterBufferDelay:i*25*.2,jitterBufferEmittedCount:i*25,estimatedPlayoutTimestamp:1e6+at}),stat(at,'audio',{packetsReceived:i*50,jitterBufferDelay:i*50*.08,jitterBufferEmittedCount:i*50,concealedSamples:i*48,totalSamplesReceived:i*48000,estimatedPlayoutTimestamp:1e6+at+30})]});
 const frames=Array.from({length:200},(_,i)=>({at:i*40,expectedDisplayTime:i*40,presentedFrames:i}));
 frames.splice(150,1);  // one frame never presented: an 80 ms gap and a skipped count
 for(let i=150;i<frames.length;i++)frames[i]={...frames[i]};
 const run={samples:[0,1,2,3,4].map(i=>sample(i*1000+1,i)),frames,fixture:{syncProbe:{count:3}},syncProbe:{markers:[1,2,3]},
  flashes:[{at:1000},{at:2000},{at:3000}],toneOnsets:[{at:1045},{at:2040},{at:3055},{at:9000}],
  server:{timeline:{frames_skipped:2,loop_lag:{p99_ms:3.5,max_ms:41,over_40ms:1}},renderer:{ratio:1.4,overhead_ms:35,lookahead_samples:5120,world_size:2}}};
 const b=benchmark(run);
 assert.equal(b.syncMarkersSeen,3);assert.equal(b.avOffsetMs,45);assert.equal(b.avOffsetSpreadMs,15);
 assert.equal(Math.round(b.videoJitterBufferMs),200);assert.equal(Math.round(b.audioJitterBufferMs),80);assert.equal(Math.round(b.jitterBufferGapMs),120);
 assert.equal(b.qpMean,30);assert.equal(b.playoutSkewMs,30);assert.equal(b.presentedFrameSkips,1);
 assert(b.stutterPerMin>0&&b.frameIntervalStdMs>0);assert.equal(Math.round(b.receivedKbps),2000);
 assert.equal(b.audioConcealedPct,.1);assert.equal(b.rendererWorldSize,2);assert.equal(b.loopLagMaxMs,41);
});

test('Sync probe case fails when markers are missing or the endpoint is disabled',()=>{
 const run={samples:[],events:[],micActivity:[],audioActivity:[],fixture:{text:'',syncProbe:{count:4}},syncProbe:{error:'HTTP 404'},flashes:[],toneOnsets:[]};
 const r=summarize(run);
 assert(r.failures.some(f=>f.startsWith('Sync probe unavailable')));assert(r.failures.includes('Sync markers not observed in both tracks'));
});
