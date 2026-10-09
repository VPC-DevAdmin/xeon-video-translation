import json
from types import SimpleNamespace
import pytest
from app.placement import reference_execution_audit

def frontend(tmp_path,operators):
    def session(name):
        p=tmp_path/name
        p.write_text(json.dumps([{'cat':'Node','args':{'provider':provider,'op_name':op}} for provider,op in operators]))
        return SimpleNamespace(end_profiling=lambda:str(p))
    return SimpleNamespace(campplus_session=session('camp.json'),speech_tokenizer_session=session('tokenizer.json'))

def test_cpu_shape_bookkeeping_is_visible(tmp_path):
    audit=reference_execution_audit(frontend(tmp_path,[('CUDAExecutionProvider','Conv'),('CPUExecutionProvider','Shape')]))
    assert audit['campplus_session']['cpu_operators']=={'Shape':1}
    assert audit['campplus_session']['cpu_neural_operators']==[]

@pytest.mark.parametrize('ops',[[('CPUExecutionProvider','Conv')],[('CUDAExecutionProvider','Conv'),('CPUExecutionProvider','MatMul')]])
def test_cpu_neural_fallback_fails(tmp_path,ops):
    with pytest.raises(RuntimeError,match='CPU neural'):
        reference_execution_audit(frontend(tmp_path,ops))
