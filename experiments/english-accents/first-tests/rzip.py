"""Read chosen files out of the VCTK zip over HTTP range requests, without fetching the archive."""
import io, sys, zipfile, urllib.request, os
URL = sys.argv[1]
class Remote(io.RawIOBase):
    def __init__(self, url):
        self.url = url; self.pos = 0; self.got = 0
        r = urllib.request.urlopen(urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'Mozilla/5.0'}))
        self.url = r.geturl(); self.size = int(r.headers['Content-Length']); self.cache = {}
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0: return b''
        B = 1 << 20; out = b''; start = self.pos
        for blk in range(start // B, (start + n - 1) // B + 1):
            if blk not in self.cache:
                a = blk * B; b = min(self.size, a + B) - 1
                r = urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': f'bytes={a}-{b}', 'User-Agent': 'Mozilla/5.0'}), timeout=120)
                d = r.read(); assert r.status == 206 and len(d) == b - a + 1, (r.status, len(d))
                if len(self.cache) > 64: self.cache.pop(next(iter(self.cache)))
                self.cache[blk] = d; self.got += len(d)
            out += self.cache[blk]
        o = start % B; self.pos += n
        return out[o:o + n]
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)
f = Remote(URL); print('size', f.size, file=sys.stderr)
z = zipfile.ZipFile(io.BufferedReader(f, 1 << 20))
names = z.namelist()
if sys.argv[2] == 'list':
    open(sys.argv[3], 'w').write('\n'.join(names)); print(len(names), 'entries')
    for n in names:
        if n.endswith('.txt') and '/txt/' not in n and 'txt/p' not in n: print(n)
else:
    out = sys.argv[3]
    for pat in sys.argv[4:]:
        for n in names:
            if n == pat or (pat.endswith('*') and n.startswith(pat[:-1])):
                if n.endswith('/'): continue
                p = os.path.join(out, n); os.makedirs(os.path.dirname(p), exist_ok=True)
                open(p, 'wb').write(z.read(n))
print('fetched MB', round(f.got / 1e6, 1), file=sys.stderr)
