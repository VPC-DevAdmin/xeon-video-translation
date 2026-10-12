import concurrent.futures,hashlib,json,os,socket,time,threading
from pathlib import Path
from urllib.parse import urlsplit
import requests
root=Path('/tavr-models'); plan=json.load(open(Path(__file__).with_name('model-download-lock.json')))
hosts_path=Path('/evaluation/network-hosts.json')
hosts=json.loads(hosts_path.read_text()) if hosts_path.exists() else {}; original=socket.getaddrinfo

def resolve(host,port,*args,**kwargs):
 if host in hosts:
  return [(socket.AF_INET,socket.SOCK_STREAM,6,'',(ip,port)) for ip in hosts[host]]
 return original(host,port,*args,**kwargs)
socket.getaddrinfo=resolve
lock=threading.Lock();manifest={}

def fetch(item):
 model,entry=item; rel=entry['path']; dest=root/model['repo'].split('/')[-1]/rel
 dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_name(dest.name+'.partial')
 if dest.exists() and dest.stat().st_size==entry['size']:
  temp=dest
 for attempt in range(8):
  try:
   if temp==dest:
    pass
   else:
    offset=temp.stat().st_size if temp.exists() else 0
    url=f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{rel}"
    response=requests.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(12,60))
    response.raise_for_status()
    if offset and response.status_code!=206:offset=0
    with temp.open('ab' if offset else 'wb') as f:
     for chunk in response.iter_content(4*1024*1024):
      if chunk:f.write(chunk)
   if temp.stat().st_size!=entry['size']:raise ValueError('Downloaded byte count differs')
   h=hashlib.sha256();git=hashlib.sha1(f"blob {entry['size']}\0".encode())
   with temp.open('rb') as f:
    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b);git.update(b)
   sha=h.hexdigest()
   if ('lfs' in entry and sha!=entry['lfs']['oid']) or ('lfs' not in entry and git.hexdigest()!=entry['oid']):
    if temp.exists():temp.unlink()
    temp=dest.with_name(dest.name+'.partial');raise ValueError('Pinned upstream checksum differs')
   if temp!=dest:temp.replace(dest)
   with lock:manifest[str(dest.relative_to(root))]=dict(sha256=sha,bytes=entry['size'],revision=model['revision']);print(json.dumps(dict(file=str(dest.relative_to(root)),status='verified',bytes=entry['size'])),flush=True)
   return
  except Exception as exc:
   with lock:print(json.dumps(dict(file=rel,attempt=attempt+1,error=type(exc).__name__)),flush=True)
   time.sleep(min(10,attempt+1))
 raise RuntimeError('Download retries exhausted: '+rel)
items=[(p,f) for p in plan for f in p['files']]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,items))
(root/'verified-models.json').write_text(json.dumps(dict(policy='tavr-pinned-download-v1',models={p['repo']:p['revision'] for p in plan},files=manifest),indent=2))
print('All pinned model files verified',flush=True)
