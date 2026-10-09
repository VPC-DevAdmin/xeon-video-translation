"""Guard presentation order across batches, without requiring CUDA weights."""
import importlib.util
from pathlib import Path
import pytest

path = Path(__file__).resolve().parents[2] / 'services/lipsync-tbdub/app/decoder.py'
spec = importlib.util.spec_from_file_location('tbdub_decoder', path)
decoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decoder)


def test_order_continues_across_partial_final_batch():
    order = decoder.PresentationOrder()
    order.accept([0, 512, 1024, 1536])
    order.accept([2048, 2560, 3072])
    assert order.audit()['frames'] == 7
    assert order.audit()['pts_step'] == 512


@pytest.mark.parametrize('tail', [[1536], [1024], [2560]])
def test_duplicate_backward_and_skipped_pts_rejected(tail):
    order = decoder.PresentationOrder()
    order.accept([0, 512, 1024, 1536])
    with pytest.raises(RuntimeError, match='frame 4'):
        order.accept(tail)


def test_nonzero_start_is_valid_for_cfr_input():
    order = decoder.PresentationOrder()
    order.accept([1536, 2048, 2560])
    assert order.audit()['first_pts'] == 1536
