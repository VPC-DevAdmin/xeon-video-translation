const {test}=require('node:test');const assert=require('node:assert/strict');const {wer,summarize}=require('./metrics.cjs');
test('WER includes insertions, deletions and punctuation normalization',()=>{assert.equal(wer('Good morning!','good morning'),0);assert.equal(wer('one two','one two two'),.5);assert.equal(wer('one two','one'),.5);});
test('Missing telemetry cannot pass',()=>{const r=summarize({samples:[],events:[],micActivity:[],audioActivity:[],fixture:{text:'hello'}});assert.equal(r.passed,false);assert(r.failures.includes('TCP relay not confirmed'));assert(r.failures.includes('Reply start missing or above 8 s'));});
test('Silence with a triggered turn fails even without transcript',()=>{const r=summarize({samples:[],events:[{type:'thinking',at:100}],micActivity:[],audioActivity:[],fixture:{text:''}});assert(r.failures.includes('False activation on non-speech'));});
test('Clean silence passes; later freezes fail while startup stays visible',()=>{
 const sample=(at,frames,freezes)=>({at,stats:[{type:'inbound-rtp',kind:'video',framesDecoded:frames,frameWidth:512,frameHeight:512,packetsLost:0,framesDropped:0,freezeCount:freezes,totalFreezesDuration:freezes*.3,jitterBufferDelay:frames*.1,jitterBufferEmittedCount:frames},{type:'transport',selectedCandidatePairId:'pair'},{id:'pair',localCandidateId:'local'},{id:'local',candidateType:'relay',relayProtocol:'tcp'}]});
 const run={samples:[sample(0,1,1),sample(2000,51,1),sample(4000,101,1)],events:[],micActivity:[],audioActivity:[],fixture:{text:''},server:{metrics:{stalls:0,renderer_errors:0}}};
 assert.equal(summarize(run).passed,true);assert(summarize(run).warnings.length);run.samples[2]=sample(4000,101,2);assert.equal(summarize(run).passed,false);
});
