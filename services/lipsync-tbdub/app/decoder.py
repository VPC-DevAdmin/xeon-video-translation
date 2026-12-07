"""Sequential NVDEC with owned CUDA tensors and presentation-order checks."""


class PresentationOrder:
    def __init__(self):
        self.first = self.last = self.step = None
        self.count = 0

    def accept(self, timestamps):
        for pts in timestamps:
            if self.last is not None:
                delta = pts - self.last
                if delta <= 0 or (self.step is not None and delta != self.step):
                    raise RuntimeError(f'NVDEC presentation order changed at frame {self.count}')
                self.step = delta
            else:
                self.first = pts
            self.last = pts
            self.count += 1

    def audit(self):
        return {'decoder': 'ThreadedDecoder', 'frames': self.count,
                'first_pts': self.first, 'last_pts': self.last, 'pts_step': self.step,
                'presentation_order_checked': True, 'owned_cuda_batches': True}


class SequentialCudaDecoder:
    def __init__(self, source):
        import torch
        import PyNvVideoCodec as nvc
        self.torch = torch
        # SimpleDecoder's batched random-access path substituted a future image
        # near EOF on our 2.2.3 B-frame input, even when its PTS stayed monotonic.
        self.decoder = nvc.ThreadedDecoder(str(source), buffer_size=12, gpu_id=0,
            use_device_memory=True, output_color_type=nvc.OutputColorType.RGBP)
        self.order = PresentationOrder()

    def __len__(self):
        return len(self.decoder)

    def read(self, count):
        if not 1 <= count <= 4:
            raise ValueError('CUDA decode batches must contain one to four frames')
        frames = self.decoder.get_batch_frames(count)
        if len(frames) != count:
            raise RuntimeError('NVDEC ended before the requested frame count')
        self.order.accept([frame.getPTS() for frame in frames])
        tensor = self.torch.stack([self.torch.from_dlpack(frame) for frame in frames])
        if tensor.device.type != 'cuda' or tensor.shape[1] != 3:
            raise RuntimeError('NVDEC did not return CUDA planar RGB')
        # Decoder surfaces expire on its next read. Finish the owned batch copy
        # on this stream before allowing those surfaces to be reused.
        self.torch.cuda.current_stream().synchronize()
        return tensor

    def audit(self):
        return self.order.audit()
