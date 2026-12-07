"""Verify actual ONNX neural execution; CUDA provider preference alone is insufficient."""
from collections import Counter
import json
from pathlib import Path

NEURAL_OPS={'Conv','FusedConv','ConvTranspose','Gemm','MatMul','FusedMatMul','Attention','MultiHeadAttention',
            'LayerNormalization','SkipLayerNormalization','BatchNormalization','InstanceNormalization','LSTM','GRU'}

def reference_execution_audit(frontend):
    result={}
    for attr in ('campplus_session','speech_tokenizer_session'):
        path=Path(getattr(frontend,attr).end_profiling())
        try:
            events=json.loads(path.read_text())
        finally:
            path.unlink(missing_ok=True)
        placements=Counter((event.get('args',{}).get('provider'),event.get('args',{}).get('op_name'))
            for event in events if event.get('cat')=='Node' and event.get('args',{}).get('provider'))
        gpu=sum(n for (provider,op),n in placements.items() if provider=='CUDAExecutionProvider')
        bad=[op for (provider,op),n in placements.items() if provider=='CPUExecutionProvider' and op in NEURAL_OPS]
        if not gpu or bad:
            raise RuntimeError(f'{attr} has no CUDA execution or CPU neural operators: {bad}')
        result[attr]={'cuda_node_calls':gpu,'cpu_operators':{op:n for (provider,op),n in placements.items() if provider=='CPUExecutionProvider'},
                      'cpu_neural_operators':bad}
    return result
