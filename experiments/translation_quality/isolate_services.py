"""Run branch services without replacing the production containers.

Build the branch's GPU images before starting. No ports are published. Production
backend configuration is inherited privately, then trial URLs are substituted.
Stop removes only containers carrying this script's ownership label.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

LABEL = 'polyglot.quality-experiment'


def docker(*args):
    return subprocess.check_output(['docker', *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'status', 'stop'])
    parser.add_argument('--name', default='quality-oct9')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--diagnostics', type=Path)
    parser.add_argument('--render-gpus', default='5,3,4')
    parser.add_argument('--voice-gpu', type=int, default=6)
    parser.add_argument('--skip-voice', action='store_true', help='Use accepted cached speech without a second TTS worker')
    parser.add_argument('--runner-gpu', type=int, default=0)
    parser.add_argument('--network', default='xeon-video-translation_default')
    parser.add_argument('--jobs-volume', default='xeon-video-translation_jobs')
    parser.add_argument('--models-volume', default='xeon-video-translation_models')
    parser.add_argument('--backend-container', default='polyglot-backend')
    parser.add_argument('--render-image', default='polyglot-quality/lipsync-tbdub:oct9')
    parser.add_argument('--voice-image', default='polyglot-demo/tts-moss:gpu')
    parser.add_argument('--runner-image', default='polyglot-demo/backend:gpu')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z][a-z0-9-]{0,40}', args.name):
        parser.error('Use a short lowercase experiment name')
    owned = docker('ps', '-aq', '--filter', f'label={LABEL}={args.name}').split()
    if args.action == 'stop':
        if owned:
            docker('rm', '-f', *owned)
        print(f'Removed {len(owned)} owned trial containers')
        return
    if args.action == 'status':
        for cid in owned:
            item = json.loads(docker('inspect', cid))[0]
            print(item['Name'].lstrip('/'), item['State']['Status'])
        return
    if owned:
        parser.error('This experiment is already running; use status or stop')
    if args.root is None or not args.root.is_absolute() or not (args.root/'backend/app').is_dir():
        parser.error('--root must be an absolute branch checkout on this host')
    if args.diagnostics is None or not args.diagnostics.is_absolute() or not (args.diagnostics/'manifest.json').is_file():
        parser.error('--diagnostics must contain the pinned diagnostic assets')
    gpus = [int(g) for g in args.render_gpus.split(',')]
    if not gpus or len(set(gpus)) != len(gpus) or any(g < 0 for g in [*gpus, args.voice_gpu, args.runner_gpu]):
        parser.error('Use unique nonnegative renderer GPU IDs')
    prefix = 'polyglot-' + args.name
    renderers = [prefix + ('-render' if i == 0 else f'-render{g}') for i, g in enumerate(gpus)]
    names = [*renderers, prefix+'-voice', prefix+'-runner']
    existing = set(docker('ps', '-a', '--format', '{{.Names}}').splitlines())
    if existing.intersection(names):
        parser.error('A requested container name is already in use; choose another --name')
    env = json.loads(docker('inspect', args.backend_container))[0]['Config']['Env']
    overrides = {'TBDUB_SERVICE_URL': f'http://{renderers[0]}:8000',
                 'TBDUB_SERVICE_URLS': ','.join(f'http://{n}:8000' for n in renderers),
                 'TBDUB_MAX_PARALLEL_WINDOWS': str(len(renderers)),
                 'TTS_MOSS_URL': f'http://{prefix}-voice:8000', 'PYTHONPATH': '/app:/shared'}
    env = [e for e in env if e.split('=', 1)[0] not in overrides]
    env += [k+'='+v for k, v in overrides.items()]
    started = []

    def launch(name, image, gpu, app, extra=(), command=()):
        cid = docker('run', '-d', '--name', name, '--label', f'{LABEL}={args.name}',
                     '--network', args.network, '--gpus', f'device={gpu}', '--shm-size', '8g',
                     '-v', args.jobs_volume+':/jobs', '-v', args.models_volume+':/models:ro',
                     '-v', str(args.root/app)+':/app/app:ro',
                     '-e', 'NVIDIA_DRIVER_CAPABILITIES=compute,utility,video', *extra, image, *command)
        started.append(cid)
        print(name, cid[:12], flush=True)

    try:
        for name, gpu in zip(renderers, gpus):
            launch(name, args.render_image, gpu, 'services/lipsync-tbdub/app',
                   ['-e', 'TBDUB_ENCODER=cuda', '-e', 'VIDEO_QC_MODEL_DIR=/diagnostics',
                    '-v', str(args.diagnostics)+':/diagnostics:ro'])
        if not args.skip_voice:
            launch(prefix+'-voice', args.voice_image, args.voice_gpu, 'services/tts-moss/app')
        launch(prefix+'-runner', args.runner_image, args.runner_gpu, 'backend/app',
               [arg for e in env for arg in ('-e', e)] + ['-v', str(args.root)+':/trial:ro'],
               ['sleep', 'infinity'])
    except Exception:
        if started:
            docker('rm', '-f', *started)
        raise


if __name__ == '__main__':
    main()
