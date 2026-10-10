"""Run a fixed-seed detail trial only after reproducing accepted V8 windows.

Inputs are preserved renderer context windows, not recuts of a delivery MP4.
Workers must already be isolated and explicitly leased. This does not deploy,
promote, download models, or alter accepted audio and production defaults.
"""
import argparse
import json
from pathlib import Path

from . import prepare, run, review
from .plan import POLICY, digest, validate, path_inside


def seal(manifest, output):
    """Seal real inputs on the shared-volume host immediately before replay."""
    cases = manifest['cases']
    if not cases or len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Choose distinct accepted windows')
    for case in cases:
        expected = case['expected']
        payload = case['payload']
        if expected['source_revision'] != run.TBDUB_SOURCE or expected['checkpoint_sha256'] != run.TBDUB_CHECKPOINT:
            raise ValueError('Accepted renderer differs from the pinned V8 worker')
        if (expected['seed'] != 42 or payload['crop_mode'] != 'tracked'
                or payload['color_mode'] != 'stable_skin' or payload['stabilize_matte'] is not True
                or expected['motion_context'] is not None):
            raise ValueError('This trial requires the reviewed seed-42 V8 controls')
        if len(expected['frame_rois']) != expected['input_frames']:
            raise ValueError('Preserve the complete context crop path')
        if expected['frames'] != payload['output_end_frame'] - payload['output_start_frame']:
            raise ValueError('Accepted core range changed')
    plan = prepare.prepare([{'id': c['id'], 'payload': c['payload']} for c in cases],
                           manifest['jobs_root'], output)
    for case in plan['cases']:
        if case['sha256']['face_track_source'] != manifest['tracking_source_sha256']:
            raise ValueError('Tracking source differs from accepted V8')
    plan['variants'] = [{'id': name, 'controls': {'seed': 42, 'source_detail_strength': strength}}
                        for name, strength in [('baseline', 0), ('detail-035', .35), ('detail-050', .5)]]
    return validate(plan)


def baseline_matches(row, expected):
    if row['status'] != 'complete':
        raise ValueError('Baseline replay failed: ' + row.get('error', 'missing output'))
    actual = row['report']
    fields = ('source_revision', 'checkpoint_sha256', 'seed', 'generated_sha256',
              'frame_rois', 'frames', 'input_frames', 'output_start_frame', 'output_end_frame',
              'face_identity', 'crop_mode', 'color_mode', 'matte_stabilization', 'motion_context')
    changed = [key for key in fields if actual.get(key) != expected[key]]
    if changed:
        raise ValueError('Accepted baseline parity failed: ' + ', '.join(changed))


def execute(manifest, worker, inventory, output):
    plan = seal(manifest, output)
    run.inventory_valid([worker], inventory)
    run.workers_valid([worker], 'visual')
    out = path_inside(output, plan['jobs_root'], False)
    if out.exists():
        raise ValueError('Use a fresh trial output directory')
    out.mkdir(parents=True)
    write = lambda name, value: (out / name).write_text(json.dumps(value, indent=2, allow_nan=False))
    write('plan.json', plan)
    write('manifest.json', manifest)
    write('gpu-inventory.json', inventory)
    rows = []
    state = {'policy': POLICY, 'kind': 'visual', 'plan_sha256': digest(out / 'plan.json'),
             'manifest_sha256': digest(out / 'manifest.json'), 'rows': rows,
             'production_defaults_changed': False, 'quality_floor_passed': None,
             'baseline_parity_passed': False, 'status': 'running',
             'selection': 'Visible improvement and human review required; no automatic promotion'}
    try:
        # Complete every replay gate before dispatching any texture candidate.
        for case, reference in zip(plan['cases'], manifest['cases']):
            row = run.execute(worker, case, plan['variants'][0], plan, out)
            rows.append(row)
            baseline_matches(row, reference['expected'])
        state['baseline_parity_passed'] = True
        for case, reference in zip(plan['cases'], manifest['cases']):
            audit = reference['detail_audit']
            if audit['video_path'] != case['payload']['video_path']:
                raise ValueError('Audit belongs to a different input')
            for key, checksum in case['sha256'].items():
                if digest(case['payload'][key]) != checksum:
                    raise ValueError('Audit input changed')
            # Confine even an audit's new output directory to this fresh suite.
            folder = path_inside(str(out / case['id'] / 'source-ablation'), out, False)
            measured = run.request(worker['url'].rstrip('/') + '/detail-audit',
                                   {**audit, 'output_dir': str(folder)})
            if (measured.get('policy') != 'source-detail-ablation-v1'
                    or measured.get('device') != 'cuda' or measured.get('cpu_offload') is not False
                    or measured.get('source_sha256') != case['sha256']['video_path']
                    or measured.get('source_revision') != run.TBDUB_SOURCE
                    or measured.get('checkpoint_sha256') != run.TBDUB_CHECKPOINT):
                raise ValueError('CUDA source ablation provenance differs')
            for key, checksum in case['sha256'].items():
                if digest(case['payload'][key]) != checksum:
                    raise ValueError('Audit input changed during measurement')
            (out / case['id'] / 'source-ablation-response.json').write_text(json.dumps(measured, indent=2))
            for variant in plan['variants'][1:]:
                row = run.execute(worker, case, variant, plan, out)
                rows.append(row)
                if row['status'] == 'complete':
                    # Only generated texture pixels may differ from the replay.
                    unchanged = dict(reference['expected'])
                    unchanged['generated_sha256'] = row['report'].get('generated_sha256')
                    baseline_matches(row, unchanged)
        state['status'] = 'complete' if all(r['status'] == 'complete' for r in rows) else 'failed'
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write('results.json', state)
        review.render(out)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--inventory', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if args.validate_only:
        print(json.dumps(seal(manifest, args.output_dir), indent=2))
        return
    if not args.worker or not args.inventory:
        parser.error('Choose an isolated leased worker and fresh physical GPU inventory')
    result = execute(manifest, json.loads(args.worker.read_text()),
                     json.loads(args.inventory.read_text()), args.output_dir)
    if result['status'] != 'complete':
        raise SystemExit('Candidate suite failed; inspect results.json')


if __name__ == '__main__':
    main()
