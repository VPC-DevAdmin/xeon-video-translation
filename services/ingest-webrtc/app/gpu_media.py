"""NVENC/NVDEC adapter for the pinned aiortc 1.15 / PyAV 17 transport.

Frames still cross host memory at aiortc's boundary. This moves the codecs to
NVIDIA hardware without claiming a zero-copy media worker. No CPU fallback.
"""

from concurrent.futures import ThreadPoolExecutor
import asyncio
import fractions
import os
import threading
import time
from importlib.metadata import version
import av
import aiortc.codecs as codecs
import aiortc.codecs.h264 as h264
from aiortc import RTCRtpSender, MediaStreamTrack
from aiortc.mediastreams import MediaStreamError
from aiortc.codecs.h264 import H264Encoder, H264Decoder
from aiortc.contrib.media import MediaRecorder, MediaRecorderContext


def enabled():
    return os.getenv("WEBRTC_GPU_CODECS", "0") == "1"


def video_fps():
    """Frame rate the sources actually produce (the assistant timeline runs at 25)."""
    return int(os.getenv("WEBRTC_VIDEO_FPS", "25"))


def encoder(width, height, bitrate=2000000):
    fps = video_fps()
    codec = av.CodecContext.create("h264_nvenc", "w")
    codec.width, codec.height = width, height
    codec.bit_rate = bitrate
    codec.pix_fmt = "yuv420p"
    # Rate control budgets bits per frame from this rate. Declaring 30 for a 25 fps
    # source under-spent the target by a sixth.
    codec.framerate = fractions.Fraction(fps)
    codec.time_base = fractions.Fraction(1, fps)
    codec.max_b_frames = 0
    # Long GOP: a periodic IDR is a large burst that, over TCP relays, stalls the
    # packets behind it once per GOP and pulses picture quality. Loss recovery
    # uses the browser's PLI/FIR, which aiortc turns into a forced IDR.
    codec.gop_size = int(os.getenv("WEBRTC_GOP_FRAMES", str(fps * 10)))
    codec.options = {
        "preset": os.getenv("WEBRTC_NVENC_PRESET", "p4"),
        "tune": "ll",
        "rc": "cbr",
        "zerolatency": "1",
        "rc-lookahead": "0",
        "delay": "0",
        "forced-idr": "1",
        "profile": "baseline",
        "level": "3.1",
        # Bounded VBV keeps frame sizes even (no multi-frame bursts on the wire).
        "bufsize": str(int(bitrate * float(os.getenv("WEBRTC_VBV_SECONDS", "0.4")))),
    }
    return codec


# Opening an NVENC session takes 140-220 ms and holds the GIL even on a worker thread,
# freezing the event loop that paces every frame. Sessions open one while the call is
# being negotiated (no media yet) and the first encoded frame takes it.
_prewarmed: dict = {}
_prewarm_lock = threading.Lock()


def prewarm(width, height):
    codec = encoder(width, height, h264.DEFAULT_BITRATE)
    codec.open()
    with _prewarm_lock:
        _prewarmed[(width, height)] = codec


def take_prewarmed(width, height):
    with _prewarm_lock:
        return _prewarmed.pop((width, height), None)


def configure_bitrate():
    """aiortc starts H.264 at 1 Mbps and clamps REMB to 0.5-3 Mbps. A 512 px face at
    25 fps needs more to keep mouth detail; REMB still lowers it under congestion."""
    # Start near the rate a tunneled link settles at: every bitrate change forces an IDR,
    # and over the TCP relay a keyframe burst delays the audio behind it. 3.2 Mbps was cut
    # to ~1 Mbps within seconds on a real remote link, then climbed back step by step
    # (14 changes in 100 s); 1.8 took three steps up on the test link.
    h264.DEFAULT_BITRATE = int(os.getenv("WEBRTC_H264_START_BITRATE", "2200000"))
    # A 512 px face below ~1.2 Mbps is visibly soft; hold that floor and let REMB act above it.
    h264.MIN_BITRATE = int(os.getenv("WEBRTC_H264_MIN_BITRATE", "1200000"))
    h264.MAX_BITRATE = int(os.getenv("WEBRTC_H264_MAX_BITRATE", "4000000"))
    if not h264.MIN_BITRATE <= h264.DEFAULT_BITRATE <= h264.MAX_BITRATE:
        raise ValueError("WEBRTC_H264_*_BITRATE must satisfy MIN <= START <= MAX")
    return h264.DEFAULT_BITRATE, h264.MIN_BITRATE, h264.MAX_BITRATE


class NvencEncoder(H264Encoder):
    def _bitrate_change_due(self, now: float) -> bool:
        """FFmpeg's NVENC reconfigure forces an IDR (verified on the XE7740), so every
        REMB step costs a keyframe burst. Cut at once on a severe drop (half or less);
        a moderate one (30%+) waits WEBRTC_BITRATE_CUT_HOLD_SECONDS since the last change so
        REMB's own oscillation does not drive it; raise (25%+) at most every
        WEBRTC_BITRATE_HOLD_SECONDS."""
        current = max(1, self.codec.bit_rate)
        change = (self.target_bitrate - current) / current
        hold = float(os.getenv("WEBRTC_BITRATE_HOLD_SECONDS", "15"))
        cut_hold = float(os.getenv("WEBRTC_BITRATE_CUT_HOLD_SECONDS", "2"))
        since = now - getattr(self, "_reconfigured_at", float("-inf"))
        if change <= -0.5 or (change <= -0.3 and since >= cut_hold) or (change >= 0.25 and since >= hold):
            self._reconfigured_at = now
            return True
        return False

    def _encode_frame(self, frame, force_keyframe):
        changed = self.codec and (
            self.codec.width != frame.width
            or self.codec.height != frame.height
        )
        if self.codec is None or changed:
            self.codec = take_prewarmed(frame.width, frame.height) or encoder(frame.width, frame.height, self.target_bitrate)
            if self.codec.bit_rate != self.target_bitrate:
                self.codec.bit_rate = self.target_bitrate
            force_keyframe = True
        elif self._bitrate_change_due(time.monotonic()):
            # FFmpeg's NVENC wrapper reconfigures bitrate on the existing session.
            # Reopening CUDA/NVENC for each REMB update stalls live video.
            self.codec.bit_rate = self.target_bitrate
            self.reconfigured = getattr(self, "reconfigured", 0) + 1
        if force_keyframe:
            self.forced_keyframes = getattr(self, "forced_keyframes", 0) + 1
        frame.pict_type = (
            av.video.frame.PictureType.I
            if force_keyframe
            else av.video.frame.PictureType.NONE
        )
        data = b"".join(bytes(packet) for packet in self.codec.encode(frame))
        yield from self._split_bitstream(data)


class NvdecDecoder(H264Decoder):
    def __init__(self):
        self.codec = av.CodecContext.create("h264_cuvid", "r")
        self.codec.options = {"flags": "+low_delay"}

    def decode(self, encoded_frame):
        # Own software-format planes before crossing from the NVDEC worker
        # to the recorder thread. The aiortc boundary is host-backed.
        return [frame.reformat(format="yuv420p") for frame in super().decode(encoded_frame)]


def install():
    if not enabled():
        return
    if version("aiortc") != "1.15.0" or version("av") != "17.1.0":
        raise RuntimeError(
            "GPU transport requires the tested aiortc/PyAV lock; qualify upgrades first"
        )
    configure_packetization()
    configure_bitrate()
    codecs.H264Encoder = NvencEncoder
    codecs.H264Decoder = NvdecDecoder


def configure_packetization():
    """Bound RTP payloads for overlay networks without re-encoding video."""
    size = int(os.getenv("WEBRTC_H264_PAYLOAD_BYTES", "1300"))
    if not 512 <= size <= 1300:
        raise ValueError("WEBRTC_H264_PAYLOAD_BYTES must be between 512 and 1300")
    h264.PACKET_MAX = size  # pinned aiortc 1.15 H264 packetizer, including RTX source payloads
    return size


def prefer_h264(pc):
    if not enabled():
        return
    video = [t for t in pc.getTransceivers() if t.kind == "video"]
    if not video:
        video = [pc.addTransceiver("video", direction="recvonly")]
    supported = [
        c
        for c in RTCRtpSender.getCapabilities("video").codecs
        if c.mimeType.lower() == "video/h264"
    ]
    for transceiver in video:
        transceiver.setCodecPreferences(supported)


def probe():
    """Exercise PyAV's own codec libraries, not the unrelated ffmpeg binary."""
    if not enabled():
        return {"ready": True, "video_codecs": "software", "host_frame_exchange": True}
    install()
    encode = encoder(256, 256)
    decode = av.CodecContext.create("h264_cuvid", "r")
    frames = 0
    for index in range(4):
        frame = av.VideoFrame(256, 256, "yuv420p")
        for plane in frame.planes:
            plane.update(bytes(plane.buffer_size))
        frame.pts, frame.time_base = index, fractions.Fraction(1, 30)
        for packet in encode.encode(frame):
            frames += len(decode.decode(packet))
    for packet in encode.encode(None):
        frames += len(decode.decode(packet))
    frames += len(decode.decode(None))
    if frames != 4:
        raise RuntimeError(f"NVENC/NVDEC round trip returned {frames}/4 frames")
    return {"ready": True, "video_codecs": "nvenc/nvdec", "host_frame_exchange": True}


class GpuRecorder(MediaRecorder):
    """Serialize NVENC/mux work off the event loop, preserving timestamps.

    Private recorder contexts are pinned and covered by adapter tests. A future
    aiortc upgrade must replace/requalify this adapter before changing the lock.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nvenc-recorder")
        self._stop_lock = asyncio.Lock()
        self._stop_task = None

    async def _MediaRecorder__run_track(self, track, context):
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            future = asyncio.get_running_loop().run_in_executor(
                self._worker, self._encode_and_mux, context, frame
            )
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                # Native NVENC work cannot be cancelled. Drain before closing files.
                await asyncio.shield(future)
                raise

    def _encode_and_mux(self, context, frame):
        context.started = True
        for packet in context.stream.encode(frame):
            self._MediaRecorder__container.mux(packet)

    async def start(self):
        tracks = self._MediaRecorder__tracks
        pending = {track for track, context in tracks.items()
                   if track.kind == "video" and not context.started}
        configured = asyncio.Event()
        if not pending:
            configured.set()

        class PrimedTrack(MediaStreamTrack):
            def __init__(self, source, context):
                super().__init__()
                self.source, self.context, self.kind = source, context, source.kind

            async def recv(self):
                if self.kind == "audio":
                    # Muxing the first AAC packet opens ALL container codecs.
                    # Wait until video dimensions are known, before NVENC opens.
                    await asyncio.wait_for(configured.wait(), timeout=15)
                frame = await self.source.recv()
                if self.kind == "video" and not self.context.started:
                    self.context.stream.width = frame.width
                    self.context.stream.height = frame.height
                    self.context.started = True
                    pending.discard(self.source)
                    if not pending:
                        configured.set()
                return frame

        for track, context in tracks.items():
            if context.task is None:
                context.task = asyncio.ensure_future(
                    self._MediaRecorder__run_track(PrimedTrack(track, context), context)
                )

    def addTrack(self, track):
        if track.kind != "video":
            return super().addTrack(track)
        stream = self._MediaRecorder__container.add_stream("h264_nvenc", rate=30)
        stream.pix_fmt = "yuv420p"
        stream.codec_context.max_b_frames = 0
        stream.options = {
            "preset": "p4",
            "tune": "ll",
            "rc": "vbr",
            "cq": "18",
            "b": "0",
        }
        self._MediaRecorder__tracks[track] = MediaRecorderContext(stream)

    def _finish(self):
        container = self._MediaRecorder__container
        try:
            for context in self._MediaRecorder__tracks.values():
                if context.started:
                    for packet in context.stream.encode(None):
                        container.mux(packet)
        finally:
            try:
                container.close()
            finally:
                self._MediaRecorder__container = None
                self._MediaRecorder__tracks = {}

    async def stop(self):
        # Cancellation of a request must not close a muxer while its native
        # encoder is still using it, or abandon the worker and output file.
        if self._stop_task is None:
            self._stop_task = asyncio.create_task(self._stop())
        try:
            await asyncio.shield(self._stop_task)
        except asyncio.CancelledError:
            await asyncio.shield(self._stop_task)
            raise

    async def _stop(self):
        async with self._stop_lock:
            if self._MediaRecorder__container is None:
                return
            tasks = [c.task for c in self._MediaRecorder__tracks.values() if c.task]
            for task in tasks:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            failures = [r for r in results if isinstance(r, Exception)]
            future = asyncio.get_running_loop().run_in_executor(self._worker, self._finish)
            try:
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    await asyncio.shield(future)
                    raise
            finally:
                self._worker.shutdown(wait=False)
            if failures:
                raise RuntimeError("GPU recording failed") from failures[0]


def recorder(path):
    return GpuRecorder(path) if enabled() else MediaRecorder(path)
