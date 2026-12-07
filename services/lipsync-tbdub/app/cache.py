"""Bounded GPU conditioning cache. Never cache generated motion or denoising."""
from collections import OrderedDict


def tensor_bytes(value):
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(v) for v in value)
    return value.numel() * value.element_size() if hasattr(value, 'numel') else 0


def owned(value):
    if isinstance(value, dict):
        return {k: owned(v) for k, v in value.items()}
    if isinstance(value, list):
        return [owned(v) for v in value]
    if isinstance(value, tuple):
        return tuple(owned(v) for v in value)
    return value.detach().clone() if hasattr(value, 'detach') else value


class ConditioningCache:
    """Caller serializes GPU access. Copies prevent pipeline mutation of entries."""
    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.items = OrderedDict()
        self.bytes = self.hits = self.misses = 0

    def get(self, key):
        if key not in self.items:
            self.misses += 1
            return None
        self.hits += 1
        self.items.move_to_end(key)
        return owned(self.items[key])

    def put(self, key, value):
        size = tensor_bytes(value)
        if size > self.max_bytes or self.max_bytes == 0:
            return
        if key in self.items:
            self.bytes -= tensor_bytes(self.items.pop(key))
        while self.items and self.bytes + size > self.max_bytes:
            self.bytes -= tensor_bytes(self.items.popitem(last=False)[1])
        self.items[key] = owned(value)
        self.bytes += size

    def audit(self):
        return {'hits': self.hits, 'misses': self.misses, 'bytes': self.bytes,
                'budget_bytes': self.max_bytes, 'entries': len(self.items)}


def install_conditioning_cache(engine):
    """Cache only deterministic reference VAE and first-clip source motion.

    The pinned upstream units still execute their original dtype conversion and
    latent assignment. Motion carried from a generated chunk is never cached.
    """
    for unit in engine.pipeline.units:
        name = type(unit).__name__
        original = unit.process
        if name == 'WanVideoUnit_ReferenceVideoEmbedder':
            def reference(pipe, ref_video, ref_latents, tiled, tile_size, tile_stride, original=original):
                key = ('ref', engine.source_key, engine.chunk_index, tiled, tuple(tile_size), tuple(tile_stride))
                result = engine.conditioning.get(key) if ref_latents is None else None
                if result is None:
                    result = original(pipe, ref_video, ref_latents, tiled, tile_size, tile_stride)
                    if ref_latents is None:
                        engine.conditioning.put(key, result)
                return result
            unit.process = reference
        elif name == 'WanVideoUnit_MotionVideoEmbedder':
            def motion(pipe, motion_video, motion_latents, latents, motion_latents_num_frames,
                       tiled, tile_size, tile_stride, original=original):
                key = ('initial-motion', engine.source_key, tiled, tuple(tile_size), tuple(tile_stride))
                initial = motion_latents is None and motion_video is not None
                cached = engine.conditioning.get(key) if initial else None
                result = original(pipe, motion_video, cached if cached is not None else motion_latents,
                                  latents, motion_latents_num_frames, tiled, tile_size, tile_stride)
                if initial and cached is None:
                    engine.conditioning.put(key, result['motion_latents'])
                return result
            unit.process = motion
