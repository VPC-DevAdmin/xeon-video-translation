"""Upstream loudness preprocessing, handling valid sub-400 ms final windows."""
import numpy as np
import pyloudnorm
from tavr.preprocess.audio import AUDIO_SR, LOUDNESS_CHUNK_S, LOUDNESS_OVERLAP, MIN_LOUDNESS_CHUNK_S, TARGET_LUFS

def _normalise_loudness(wave: np.ndarray) -> np.ndarray:
    step = int(LOUDNESS_CHUNK_S * AUDIO_SR)
    overlap = int(step * LOUDNESS_OVERLAP)
    meter = pyloudnorm.Meter(AUDIO_SR)

    pieces: list[np.ndarray] = []
    start = 0
    while start < len(wave):
        chunk = wave[start : start + step]
        if len(chunk) < AUDIO_SR * MIN_LOUDNESS_CHUNK_S:
            if pieces:
                pieces[-1] = np.concatenate([pieces[-1], chunk])
            break
        window_meter = meter if len(chunk) >= AUDIO_SR * meter.block_size else pyloudnorm.Meter(AUDIO_SR, block_size=len(chunk) / AUDIO_SR)
        loudness = window_meter.integrated_loudness(chunk)
        quiet = not np.isfinite(loudness) or loudness <= -70
        pieces.append(chunk if quiet else pyloudnorm.normalize.loudness(chunk, loudness, TARGET_LUFS))
        start += step - overlap

    if not pieces:
        return wave
    if len(pieces) == 1:
        return pieces[0]

    output = np.zeros(sum(len(piece) for piece in pieces) - overlap * (len(pieces) - 1))
    output[: len(pieces[0])] = pieces[0]
    cursor = len(pieces[0]) - overlap
    for piece in pieces[1:]:
        if overlap > 0 and cursor > 0 and cursor + overlap <= len(output) and overlap <= len(piece):
            output[cursor : cursor + overlap] *= np.linspace(1, 0, overlap)
            output[cursor : cursor + overlap] += piece[:overlap] * np.linspace(0, 1, overlap)
            tail = min(len(piece) - overlap, len(output) - cursor - overlap)
            if tail > 0:
                output[cursor + overlap : cursor + overlap + tail] = piece[overlap : overlap + tail]
        else:
            end = min(cursor + len(piece), len(output))
            output[cursor:end] = piece[: end - cursor]
        cursor += len(piece) - overlap
    return output[: len(wave)] if len(output) > len(wave) else np.pad(output, (0, len(wave) - len(output)))
