const {test}=require('node:test'),assert=require('node:assert/strict');
const {decodeRecordingChunk}=require('./recording.cjs');
test('Recording data URI supports comma-separated codecs',()=>{
 const bytes=Buffer.from('1a45dfa3','hex');
 for(const mime of ['video/webm','video/webm;codecs=vp8,opus'])assert.deepEqual(decodeRecordingChunk(`data:${mime};base64,${bytes.toString('base64')}`),bytes);
});
test('Invalid recording payload fails explicitly',()=>{
 for(const value of ['opus;base64','data:video/webm;base64,','data:video/webm;base64,%%%'])assert.throws(()=>decodeRecordingChunk(value));
});
