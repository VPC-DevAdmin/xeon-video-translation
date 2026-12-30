"""Small tests work in a checkout without the local movie library."""

import json
import subprocess
from pathlib import Path

import compare
import pytest

HERE = Path(__file__).resolve().parent


def test_locked_record():
    spec = json.loads((HERE / "seine-f.json").read_text())
    record = HERE / spec["render_record"]
    compare.verify_file(record, spec["render_record_sha256"])
    data = json.loads(record.read_text())
    assert data["scene"] == "SeineF"
    assert data["profile"]["scale"] == 1
    assert data["windows"] == [{"start": 437, "end": 812, "edit_sha256": []}]
    assert data["baseline"] == "SeineEFlare"
    assert spec["review"]["decision"] == "accepted"
    frames = [n for n, _ in spec["reference_frames"]]
    assert frames == sorted(set(frames)) and frames[0] == 0 and frames[-1] == 359


def test_reference_hash_rejects_substitute(tmp_path):
    manifest = json.loads((HERE / "seine-f.json").read_text())
    p = tmp_path / "SeineF-English.mp4"
    p.write_bytes(b"different encode")
    with pytest.raises(ValueError, match="Reference changed"):
        compare.reference(manifest, p)


def test_source_timing_is_separate_from_approval():
    data = json.loads((HERE / "SeineF.scene.json").read_text())
    assert compare.match(data, data).startswith("matching")
    assert "unknown" in compare.match(data, None)
    for patch in ({"start": 438}, {"windows": []}, {"analysis": {"source": "other"}}):
        assert compare.match(data, {**data, **patch}).startswith("different")


def test_local_timestamp_fault(monkeypatch):
    frames = [{"best_effort_timestamp_time": f"{i / 24:.6f}"} for i in range(360)]
    monkeypatch.setattr(
        subprocess, "check_output", lambda cmd: json.dumps({"frames": frames})
    )
    assert compare.same_clock("clip")
    frames[45] = frames[44]
    assert not compare.same_clock("clip")
