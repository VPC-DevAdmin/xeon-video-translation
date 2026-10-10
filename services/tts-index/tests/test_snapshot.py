import json
from pathlib import Path
import pytest
from app.engine import validate,sha,MODEL_REVISION,SOURCE_REVISION


def snapshot(root):
    # Exact required filenames from the published 2.5 snapshot, not 2.0's BPE.
    files=('config.yaml','gpt.pth','codec.pth','s2mel.pth','wav2vec2bert_stats.pt',
        'multilingual_zh_ja_yue_char_del.tiktoken','feat1.pt','feat2.pt',
        'hf_cache/campplus_cn_common.bin','hf_cache/bigvgan/config.json',
        'hf_cache/bigvgan/bigvgan_generator.pt','hf_cache/w2v-bert-2.0/config.json',
        'hf_cache/w2v-bert-2.0/preprocessor_config.json')
    for name in files:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture')
    manifest={'model_revision':MODEL_REVISION,'source_revision':SOURCE_REVISION,
        'repositories':[{'revision':r} for r in (MODEL_REVISION,'da985ba0987f70aaeb84a80f2851cfac8c697a7b',
            'e4b6ede7ce16997aff4ae69fbca1f0175e2afede','633ff708ed5b74903e86ff1298cf4a98e921c513')],
        'files':{name:sha(root/name) for name in files}}
    (root/'download-manifest.json').write_text(json.dumps(manifest))


def test_published_tokenizer_layout_and_no_unsealed_files(tmp_path):
    snapshot(tmp_path);assert validate(tmp_path)
    (tmp_path/'injected.pth').write_bytes(b'new-model')
    with pytest.raises(RuntimeError,match='Unsealed'):validate(tmp_path)


def test_changed_model_bytes_and_path_escape_are_rejected(tmp_path):
    snapshot(tmp_path);(tmp_path/'gpt.pth').write_bytes(b'changed')
    with pytest.raises(RuntimeError,match='checksum'):validate(tmp_path)
    snapshot(tmp_path)
    outside=tmp_path.parent/(tmp_path.name+'-outside');outside.write_bytes(b'outside')
    path=tmp_path/'download-manifest.json';manifest=json.loads(path.read_text())
    manifest['files']['../'+outside.name]=sha(outside);path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError,match='checksum'):validate(tmp_path)


def test_missing_tokenizer_is_not_a_valid_snapshot(tmp_path):
    snapshot(tmp_path);path=tmp_path/'download-manifest.json';manifest=json.loads(path.read_text())
    manifest['files'].pop('multilingual_zh_ja_yue_char_del.tiktoken');path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError,match='Incomplete'):validate(tmp_path)
