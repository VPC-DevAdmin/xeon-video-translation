const fs=require('node:fs');
const {execFileSync}=require('node:child_process');
function decodeRecordingChunk(uri){
 const marker=';base64,',offset=uri.indexOf(marker);
 if(!uri.startsWith('data:')||offset<0)throw Error('Invalid recording data URI');
 const encoded=uri.slice(offset+marker.length);
 if(!encoded||!/^[A-Za-z0-9+/]*={0,2}$/.test(encoded))throw Error('Invalid recording base64');
 return Buffer.from(encoded,'base64');
}
function verifyRecording(file){
 const fd=fs.openSync(file,'r'),header=Buffer.alloc(4);
 try{fs.readSync(fd,header,0,4,0);}finally{fs.closeSync(fd);}
 if(header.toString('hex')!=='1a45dfa3')throw Error('Recording is not WebM');
 const report=JSON.parse(execFileSync('ffprobe',['-v','error','-show_streams','-of','json',file],{encoding:'utf8'}));
 for(const kind of ['audio','video'])if(!report.streams.some(s=>s.codec_type===kind))throw Error(`Recording missing ${kind}`);
}
module.exports={decodeRecordingChunk,verifyRecording};
