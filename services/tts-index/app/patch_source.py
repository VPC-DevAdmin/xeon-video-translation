"""Small, fail-closed adaptation of the exact upstream IndexTTS2.5 release."""
from pathlib import Path
import hashlib

SOURCE_REVISION='d9e41aac89fd00b3d71497fddb287b7f24613712'
ORIGINAL_SHA256='b69330053ed603530458bb181029b3abb4c83dc57c811e70837c04141293b56a'


def patch(path):
    path=Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ORIGINAL_SHA256:raise RuntimeError('Index upstream source checksum differs')
    text=path.read_text()
    replacements={
        'torchaudio.transforms.Resample(sr, 22050)(audio)':
            'torchaudio.transforms.Resample(sr, 22050).to(audio.device)(audio)',
        'torchaudio.transforms.Resample(sr, 16000)(audio)':
            'torchaudio.transforms.Resample(sr, 16000).to(audio.device)(audio)',
        'wavs.append(wav.cpu())  # to cpu before saving':'wavs.append(wav)',
        'return torch.zeros(channel_size, sil_dur)':'return wavs[0].new_zeros(channel_size, sil_dur)',
        'sil_tensor = torch.zeros(channel_size, sil_dur)':'sil_tensor = wavs[0].new_zeros(channel_size, sil_dur)',
    }
    for before,after in replacements.items():
        if text.count(before)!=1:raise RuntimeError('IndexTTS source differs from pinned adaptation: '+before)
        text=text.replace(before,after)
    path.write_text(text)


if __name__=='__main__':
    import sys
    patch(sys.argv[1])
