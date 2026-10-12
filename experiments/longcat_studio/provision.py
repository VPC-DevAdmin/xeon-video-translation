"""Resume and verify only the public model files in the checked-in lockfile."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import socket
import threading
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--lock',type=Path,default=Path(__file__).with_name('runtime-lock.json'))
    p.add_argument('--dns-map',type=Path,help='Optional observed host/IP map; HTTPS certificate validation remains enabled')
    args=p.parse_args();import requests
    plan=json.loads(args.lock.read_text())['download_plan'];root=args.output;manifest={};guard=threading.Lock()
    if args.dns_map:
        hosts=json.loads(args.dns_map.read_text());original=socket.getaddrinfo
        def resolve(host,port,*more,**kw):
            if host in hosts:return [(socket.AF_INET,socket.SOCK_STREAM,6,'',(ip,port)) for ip in hosts[host]]
            return original(host,port,*more,**kw)
        socket.getaddrinfo=resolve
    def fetch(item):
        model,entry=item;relative=Path(model['repo'].split('/')[-1])/entry['path'];dest=root/relative
        if not dest.resolve().is_relative_to(root.resolve()):raise ValueError('Model path escaped output directory')
        dest.parent.mkdir(parents=True,exist_ok=True);temporary=dest.with_name(dest.name+'.partial')
        if dest.is_file() and dest.stat().st_size==entry['size']:temporary=dest
        for attempt in range(8):
            try:
                if temporary!=dest:
                    offset=temporary.stat().st_size if temporary.exists() else 0
                    if offset>entry['size']:temporary.unlink();offset=0
                    url=f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{entry['path']}"
                    with requests.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},
                                      stream=True,timeout=(12,60)) as response:
                        response.raise_for_status()
                        if offset and response.status_code!=206:offset=0
                        with temporary.open('ab' if offset else 'wb') as f:
                            for chunk in response.iter_content(4*1024*1024):
                                if chunk:f.write(chunk)
                if temporary.stat().st_size!=entry['size']:raise ValueError('Downloaded byte count differs')
                h=hashlib.sha256();git=hashlib.sha1(f"blob {entry['size']}\0".encode())
                with temporary.open('rb') as f:
                    for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block);git.update(block)
                sha=h.hexdigest()
                if ('lfs' in entry and sha!=entry['lfs']['oid']) or ('lfs' not in entry and git.hexdigest()!=entry['oid']):
                    temporary.unlink();temporary=dest.with_name(dest.name+'.partial')
                    raise ValueError('Pinned upstream checksum differs')
                if temporary!=dest:temporary.replace(dest)
                with guard:
                    manifest[str(relative)]=dict(sha256=sha,bytes=entry['size'],revision=model['revision'])
                    print(json.dumps(dict(file=str(relative),status='verified',bytes=entry['size'])),flush=True)
                return
            except Exception as exc:
                with guard:print(json.dumps(dict(file=str(relative),attempt=attempt+1,error=type(exc).__name__)),flush=True)
                time.sleep(min(10,attempt+1))
        raise RuntimeError('Download retries exhausted: '+str(relative))
    items=[(model,f) for model in plan for f in model['files']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,items))
    temporary=root/'verified-models.pending.json'
    temporary.write_text(json.dumps(dict(policy='longcat-pinned-download-v1',
        models={model['repo']:model['revision'] for model in plan},files=manifest),indent=2))
    temporary.replace(root/'verified-models.json');print('All pinned model files verified',flush=True)


if __name__=='__main__':main()
