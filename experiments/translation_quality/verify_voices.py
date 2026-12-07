"""GPU ASR and speaker diagnostics without mutating benchmark WAVs.

Run in the backend environment with PYTHONPATH=/app:/app/shared. ASR is an
engineering check, not a native-speaker perceptual or pronunciation rating.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def main():
    parser=argparse.ArgumentParser();parser.add_argument('reports',nargs='+',type=Path);parser.add_argument('--reference-root',type=Path);args=parser.parse_args()
    from app.pipeline import transcribe,tts
    import numpy as np,soundfile as sf
    model=transcribe._get_model();embeddings={}
    for source in args.reports:
        report=json.loads(source.read_text());rows=[]
        for row in report['lines']:
            if 'error' in row:rows.append(row);continue
            path=Path(row['path']);ref=Path(report['manifest']['references'][row['speaker']]['audio'])
            if args.reference_root is not None:
                ref=args.reference_root/ref.name
            if ref not in embeddings:embeddings[ref]=tts._speaker_embedding(ref)
            spans,_=model.transcribe(str(path),language='es',beam_size=5,word_timestamps=True,vad_filter=False)
            spans=list(spans);words=[w for span in spans for w in (span.words or [])]
            data,rate=sf.read(path,dtype='float32')
            with tempfile.TemporaryDirectory(dir=source.parent) as directory:
                copy=Path(directory)/'verification.wav';shutil.copyfile(path,copy)
                decision=tts._trim_tail_via_whisper(copy,'es',row['text'],beam_size=5)
                trimmed_seconds=tts._probe_duration(copy)
            rows.append({**row,'recognized':' '.join(s.text.strip() for s in spans),
                'verification':decision,'verified_clean_seconds':trimmed_seconds,
                'current_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'speaker_similarity':tts._speaker_similarity(path,embeddings[ref]),
                'full_scale_samples':int((np.abs(data)>=.999).sum()),
                'min_word_probability':min((w.probability for w in words),default=0)})
            source.with_name('verification.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
            print(json.dumps({'report':str(source),'index':row['index'],'take':row.get('take'),
                'verification':decision,'recognized':rows[-1]['recognized'],'speaker_similarity':rows[-1]['speaker_similarity']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
