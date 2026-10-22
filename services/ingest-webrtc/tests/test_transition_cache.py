import hashlib
import json
import numpy as np
from app.transition_cache import refined_frames


def fixture(tmp_path):
    clips = tmp_path / 'clips'; clips.mkdir()
    transitions = tmp_path / 'transitions'; transitions.mkdir()
    source = clips / 'clip.npz'
    data = dict(frames=np.zeros((10,2,2,3),np.uint8), audio48=np.zeros(19200,np.int16),
                kind=np.array('opener_think'),text=np.array('hello'),pose=np.array('front'))
    data['audio48'][:1000] = 10
    np.savez(source, **data)
    changed = {**data,'frames':data['frames'].copy()};changed['frames'][-4:] = 5
    candidate=transitions/source.name;np.savez(candidate, **changed)
    target=np.ones((2,2,3),np.uint8)
    manifest=dict(policy='experimental-flow-tail-v1',reviewed=True,
                  target_frame_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                  rows=[dict(file=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                             candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),changed_frames=4)])
    (transitions/'manifest.json').write_text(json.dumps(manifest))
    return source,data,target,candidate,manifest


def test_reviewed_silent_tail_preserves_spoken_frames_and_audio(tmp_path):
    source,data,target,_,_=fixture(tmp_path)
    frames,used=refined_frames(source,data,target)
    assert used and np.all(frames[-4:]==5)
    assert np.array_equal(frames[:-4],data['frames'][:-4])


def test_different_pose_or_unreviewed_asset_is_not_loaded(tmp_path):
    source,data,target,_,manifest=fixture(tmp_path)
    assert not refined_frames(source,data,target+1)[1]
    manifest['reviewed']=False
    (source.parent.parent/'transitions/manifest.json').write_text(json.dumps(manifest))
    assert not refined_frames(source,data,target)[1]


def test_modified_candidate_or_source_is_not_loaded(tmp_path):
    source,data,target,candidate,_=fixture(tmp_path)
    candidate.write_bytes(candidate.read_bytes()+b'changed')
    assert not refined_frames(source,data,target)[1]


def test_matching_hash_cannot_authorize_a_spoken_frame_change(tmp_path):
    source,data,target,candidate,manifest=fixture(tmp_path)
    changed={**data,'frames':data['frames'].copy()};changed['frames'][0]=5
    np.savez(candidate,**changed)
    manifest['rows'][0]['candidate_sha256']=hashlib.sha256(candidate.read_bytes()).hexdigest()
    (source.parent.parent/'transitions/manifest.json').write_text(json.dumps(manifest))
    assert not refined_frames(source,data,target)[1]


def test_non_silent_tail_is_not_loaded(tmp_path):
    source,data,target,candidate,manifest=fixture(tmp_path)
    data['audio48'][-1]=100
    np.savez(source,**data);np.savez(candidate,**data)
    row=manifest['rows'][0];row['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest();row['candidate_sha256']=hashlib.sha256(candidate.read_bytes()).hexdigest()
    (source.parent.parent/'transitions/manifest.json').write_text(json.dumps(manifest))
    assert not refined_frames(source,data,target)[1]


def test_listening_cache_requires_review_hashes_and_motion_bounds(tmp_path):
    from app.transition_cache import listening_frames
    original = np.zeros((55, 16, 16, 3), np.uint8)
    source = tmp_path / 'idle-front.npz'
    np.savez_compressed(source, idle=original)
    root = tmp_path / 'listening'
    root.mkdir()
    candidate = root / 'listening.npz'
    frames = np.ones((300, 16, 16, 3), np.uint8)
    np.savez_compressed(candidate, idle=frames)
    manifest = {'policy':'bounded-listening-v1', 'reviewed':False, 'fps':25, 'frames':300,
                'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                'candidate_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest()}
    path = root / 'manifest.json'
    path.write_text(json.dumps(manifest))
    assert not listening_frames(source, original)[1]
    manifest['reviewed'] = True
    path.write_text(json.dumps(manifest))
    loaded, valid = listening_frames(source, original)
    assert valid and np.array_equal(loaded, frames)
    frames[100] = 50  # A matching hash cannot authorize an excessive pose change.
    np.savez_compressed(candidate, idle=frames)
    manifest['candidate_sha256'] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    assert not listening_frames(source, original)[1]
    source.write_bytes(b'stale portrait cache')
    assert not listening_frames(source, original)[1]
