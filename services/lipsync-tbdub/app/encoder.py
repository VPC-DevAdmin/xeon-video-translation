"""GPU-resident NVENC input; only compressed packets reach host memory."""
from collections import deque
import os
from pathlib import Path
import subprocess


class CudaArray:
    def __init__(self, tensor):
        self.tensor = tensor
        self.__cuda_array_interface__ = {
            'shape':tuple(tensor.shape), 'strides':tuple(tensor.stride()),
            'typestr':'|u1', 'data':(tensor.data_ptr(), False), 'version':3}


class CudaFrame:
    def __init__(self, tensor):
        self.tensor = tensor
        self.array = CudaArray(tensor)

    def cuda(self):
        return self.array


class GpuEncoder:
    """Keep the legacy RGB tensors untouched and encode full-scene CUDA RGBA.

    Explicit P7/HQ settings. This backend requires a parity/quality approval;
    it never silently changes encoder or sends frames to a CPU codec.
    """
    def __init__(self, output, width, height):
        import torch
        import PyNvVideoCodec as nvc
        self.torch, self.nvc = torch, nvc
        self.output = Path(output)
        self.tmp = self.output.with_name(self.output.stem+'.encoding.mp4')
        self.tagged = self.output.with_name(self.output.stem+'.color.mp4')
        self.frames = self.packets = 0
        self.retained = deque()
        self.encoder = nvc.CreateEncoder(width, height, 'ABGR', False, gpu_id=0,
            codec='h264', fps=25, preset='P7', tuning_info='high_quality',
            rc='vbr', cq=16, bitrate=0, maxbitrate=0, bf=3, gop=250,
            colorspace='bt709', cudastream=torch.cuda.current_stream().cuda_stream)
        params = self.encoder.GetEncodeReconfigureParams()
        if params.targetQuality != 16 or params.frameRateNum != 25 or params.frameRateDen != 1:
            raise RuntimeError('GPU encoder did not apply the frozen quality/rate settings')
        self.muxer = nvc.FFmpegMuxer(file_path=str(self.tmp), media_format=nvc.GetMediaFormat(str(self.tmp)),
            codec='h264', width=width, height=height, fps_num=25, fps_den=1,
            timebase_num=1, timebase_den=90000, extradata=self.encoder.GetSequenceParams())
        self.muxer.SetUniformPtsIncrement(3600)

    def _packets(self, packets):
        for packet in packets:
            self.muxer.MuxVideoPacket(bytes(packet['data']),packet['picture_type'],packet['timestamp'])
            self.packets += 1
        # Encode copies input surfaces into its own queue. Keep a full GOP-sized
        # lookahead margin of owned inputs until output packets are returned.
        while len(self.retained) > self.frames-self.packets+4:
            self.retained.popleft()

    def write(self, frames):
        torch = self.torch
        if frames.device.type != 'cuda' or frames.dtype != torch.uint8 or frames.shape[1] != 3:
            raise ValueError('Encoder requires owned CUDA uint8 RGB frames')
        if os.environ.get('TBDUB_VERIFY_ENCODING','0') == '1':
            import numpy as np
            for i, frame in enumerate(frames):
                if (self.frames+i)%25 == 0:
                    np.save(self.output.with_name(self.output.stem+f'.reference-{self.frames+i:04d}.npy'),
                            frame.cpu().numpy())
        rgba = torch.cat((frames.permute(0,2,3,1),
                          torch.full((*frames.shape[:1],frames.shape[2],frames.shape[3],1),255,
                                     dtype=torch.uint8,device=frames.device)),dim=3).contiguous()
        # Producer data must be complete before NVENC consumes the CAI surfaces.
        torch.cuda.current_stream().synchronize()
        for tensor in rgba:
            frame = CudaFrame(tensor)
            self.retained.append(frame)
            params = self.nvc.NV_ENC_PIC_PARAMS()
            params.inputTimeStamp = self.frames
            self.frames += 1
            self._packets(self.encoder.Encode(frame, params))

    def finish(self, expected):
        self._packets(self.encoder.EndEncode())
        self.muxer.Finalize()
        # Finalize drains packets; the C++ destructor writes the MP4 trailer
        # and closes AVIO. Release it before probing or atomically publishing.
        self.muxer = None
        if self.frames != expected or self.packets != expected:
            raise RuntimeError('GPU encoder lost frames or packets')
        # One packet per frame was muxed: count what the file holds without decoding
        # it (counting decoded frames took longer than encoding them).
        actual = int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-count_packets','-show_entries','stream=nb_read_packets','-of','csv=p=0',str(self.tmp)],text=True).strip())
        if actual != expected:
            raise RuntimeError('GPU encoder output has the wrong frame count')
        # The pinned 2.2.3 ABGR path with explicit colorspace produces full-range
        # BT.709 samples but omits VUI tags on this SDK/hardware. Set matching
        # metadata without touching or re-encoding those samples. Encoding
        # acceptance tests compare decoded frames to the untouched RGB input.
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(self.tmp),'-an','-c:v','copy',
            '-bsf:v','h264_metadata=video_full_range_flag=1:colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1',
            '-movflags','+faststart',str(self.tagged)],check=True,timeout=120)
        os.replace(self.tagged, self.output)
        self.tmp.unlink(missing_ok=True)
        self.retained.clear()

    def abort(self):
        self.muxer = None
        self.encoder = None
        self.retained.clear()
        self.tmp.unlink(missing_ok=True)
        self.tagged.unlink(missing_ok=True)
