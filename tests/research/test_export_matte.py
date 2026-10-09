import importlib.util
from pathlib import Path
import pytest
torch=pytest.importorskip('torch')
ROOT=Path(__file__).resolve().parents[2]/'services/lipsync-tbdub/app'
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
foreground=load('foreground');export=load('export_review')


def test_background_tint_negative_control_flags_exported_pixels(monkeypatch):
    import sys,types
    package=types.ModuleType('app');package.__path__=[str(ROOT)]
    monkeypatch.setitem(sys.modules,'app',package)
    monkeypatch.setitem(sys.modules,'app.foreground',foreground)
    export.__package__='app'
    reference=torch.full((3,3,128,128),100,dtype=torch.uint8)
    labels=torch.zeros(3,128,128,dtype=torch.uint8);labels[:,40:88,40:88]=1
    assert export.background_audit(reference,reference,labels,0,3)['review_frames']==[]
    tinted=reference.clone();tinted[1,0]+=12
    report=export.background_audit(tinted,reference,labels,0,3)
    assert report['review_frames']==[1] and report['maximum_channel_bias']==12


def test_exterior_matte_median_preserves_opaque_head_pixels_and_removes_one_frame_flare():
    alpha=torch.zeros(3,1,64,64);alpha[:,:,20:45,20:45]=1
    alpha[1,:,18:20,22:42]=.8  # a one-frame exterior classifier flare
    result,support=foreground.stabilize_masks(alpha,[[0,0,128]]*3)
    assert torch.equal(result[alpha==1],alpha[alpha==1])
    assert result[1,:,18:20,22:42].eq(0).all()
    assert torch.equal(result[0],alpha[0]) and torch.equal(result[2],alpha[2])
    assert torch.equal(support,result>0)


def test_matte_registration_resets_on_abrupt_crop_changes():
    alpha=torch.zeros(3,1,64,64);alpha[:,:,20:45,20:45]=1;alpha[1,:,18:20]=.8
    result,_=foreground.stabilize_masks(alpha,[[0,0,128],[50,0,128],[100,0,128]])
    assert torch.equal(result,alpha)


def test_export_rejects_overlaps_missing_tracked_rois_and_out_of_scene_crops():
    row={'start_frame':0,'end_frame':100,'roi':[0,0,100]}
    export.validate_windows([row],200,1920,1080)
    for rows in ([row,{**row,'start_frame':50,'end_frame':150}],
                 [{**row,'frame_rois':[[0,0,100]]}],
                 [{**row,'roi':[1880,0,100]}],
                 [{**row,'end_frame':451}],
                 [{**row,'start_frame':True}]):
        with pytest.raises(ValueError):export.validate_windows(rows,500,1920,1080)


def test_decoded_review_keeps_overlapping_context_and_reports_boundary_frames(monkeypatch,tmp_path):
    import sys,types,importlib
    package=types.ModuleType('gpu_review');package.__path__=[str(ROOT)]
    monkeypatch.setitem(sys.modules,'gpu_review',package)
    checked=importlib.import_module('gpu_review.export_review')
    decoder=importlib.import_module('gpu_review.decoder');engine=importlib.import_module('gpu_review.engine')
    learned=importlib.import_module('gpu_review.learned_diagnostics')
    class Decode:
        def __init__(self,path):self.position=0
        def __len__(self):return 60
        def read(self,n):
            a=torch.arange(self.position,self.position+n,dtype=torch.uint8)[:,None,None,None].expand(n,3,128,128).clone()
            self.position+=n;return a
        def audit(self):return {'frames':self.position}
    class Parser:
        def parse(self,values):return torch.ones(len(values),512,512,dtype=torch.uint8),0.
    calls=[]
    def evaluate(g,r,audio,first,last,**kwargs):
        assert torch.equal(g,r)
        assert int(g[first,0,0,0])==20*len(calls)
        calls.append(kwargs)
        return {'sync':None,'flow_excess_mean':0.}
    monkeypatch.setattr(decoder,'SequentialCudaDecoder',Decode)
    monkeypatch.setattr(engine,'probe',lambda p:{'streams':[{'codec_type':'video','avg_frame_rate':'25/1','width':128,'height':128}]})
    monkeypatch.setattr(learned,'evaluate',evaluate)
    source=tmp_path/'source';source.write_bytes(b'source');video=tmp_path/'video';video.write_bytes(b'video');audio=tmp_path/'audio';audio.write_bytes(b'audio')
    req=types.SimpleNamespace(source_path=source,video_path=video,audio_path=audio,source_first_frame=0,audio_offset_frames=0,cut_frames=[],
        windows=[{'start_frame':i,'end_frame':i+20,'roi':[0,0,128]} for i in (0,20,40)])
    report=checked.review(req,Parser())
    assert len(report['windows'])==3
    assert report['decoder_audit']['final']['frames']==60
    assert calls==[{'audio_start_frame':0,'audio_frames':35},{'audio_start_frame':5,'audio_frames':50},{'audio_start_frame':25,'audio_frames':35}]


def test_outgoing_face_is_checked_during_another_faces_speech(monkeypatch,tmp_path):
    import sys,types,importlib
    import torch.nn.functional as F
    package=types.ModuleType('outgoing_review');package.__path__=[str(ROOT)]
    monkeypatch.setitem(sys.modules,'outgoing_review',package)
    checked=importlib.import_module('outgoing_review.export_review')
    decoder=importlib.import_module('outgoing_review.decoder');engine=importlib.import_module('outgoing_review.engine')
    learned=importlib.import_module('outgoing_review.learned_diagnostics')
    torch.manual_seed(4);image=torch.randint(20,230,(1,3,128,240),dtype=torch.uint8)
    class Decode:
        def __init__(self,path):self.position=0;self.final=Path(path).name=='video'
        def __len__(self):return 60
        def read(self,n):
            a=image.repeat(n,1,1,1)
            for j in range(n):
                if self.final and 20<=self.position+j<29:
                    a[j:j+1,:,:100,:100]=F.avg_pool2d(a[j:j+1,:,:100,:100].float(),3,1,1).round().byte()
            self.position+=n;return a
        def audit(self):return {'frames':self.position}
    class Parser:
        def parse(self,values):
            labels=torch.ones(len(values),512,512,dtype=torch.uint8);labels[:,350:366,240:270]=12
            return labels,0.
    def evaluate(g,r,*a,**kw):
        assert torch.equal(g,r)  # active speaker is completely unchanged
        return {'sync':None,'flow_excess_mean':0.}
    monkeypatch.setattr(decoder,'SequentialCudaDecoder',Decode)
    monkeypatch.setattr(engine,'probe',lambda p:{'streams':[{'codec_type':'video','avg_frame_rate':'25/1','width':240,'height':128}]})
    monkeypatch.setattr(learned,'evaluate',evaluate)
    source=tmp_path/'source';source.write_bytes(b's');video=tmp_path/'video';video.write_bytes(b'v');audio=tmp_path/'audio';audio.write_bytes(b'a')
    req=types.SimpleNamespace(source_path=source,video_path=video,audio_path=audio,source_first_frame=0,audio_offset_frames=0,
        cut_frames=[20],windows=[{'start_frame':0,'end_frame':60,'roi':[130,0,100]}],
        handoffs=[{'start_frame':18,'end_frame':32,'roi':[0,0,100]}])
    report=checked.review(req,Parser())
    assert report['handoffs'][0]['appearance_transition']['review_frames']==[11]  # frame29, with cut20 suppressed
    assert 1.16 in report['review_seconds']
    assert report['decoder_audit']['final']['frames']==60
