"""15-second E5 V5. Run from london-e5-05. Background, then Wan actors, then V4C-H."""
import sys
sys.path[:0]=['.','r2','v5c','v5']
from revise import *
from render import cars
T=np.arange(375)/25
base[480:556,700:760]=plate('E345/E5-empty-rail.png')[480:556,700:760]
def road(out,t):
    # Populate the approaches too so there is traffic throughout the longer shot.
    for lane,origins,speed in [(0,[264,316,362,413,472,538,586,675,735,781,854,927],-23),(1,[-80,-18,77,163,220,252,331,392,445,510,571],26)]:
        for j,start in enumerate(origins):
            x=start+speed*t
            if x<=333 or x>=570:continue
            car=cars[(0,3,0,0)[j%4] if not lane else (1,2,2,1,2)[j%5]]
            h,w=car.shape[:2]
            y=549.5-.026*(x-360)-h-lane
            xx,yy=int(x),int(y)
            f=cv.warpAffine(car,np.float32([[1,0,x-xx],[0,1,y-yy]]),(w+1,h+1))
            px=np.arange(xx,xx+w+1)
            visible=(px>=357)&(px<568)
            roi=out[yy:yy+h+1,xx:xx+w+1]
            roi[:,visible]=np.clip(roi[:,visible]*(1-f[:,visible,3:])+f[:,visible,:3]+.5,0,255)
leaves=[(816,800,.55,-29,2),(832,803,.6,18,5),(811,808,.48,6,1),(847,825,.64,44,25),(870,895,1,0,40),(724,991,1.07,-41,17),(762,983,.91,67,26),(739,1004,.77,21,6),(1730,932,.88,-23,42),(1805,849,.68,38,15)]
def group(out,t):
    out[area]=clean
    out[855:892,1715:1771]=floor[855:892,1715:1771]
    for j,(x,y,size,angle,d) in enumerate(leaves):
        lag=(x-720)*.0008+(j*17%9)*.06
        a=.74*ease(t,.51+lag,1.15+lag+.04*(j%5))+.26*ease(t,6.1+lag,6.65+lag)
        b=.6*ease(t,4.1+lag,4.55+lag)+.4*ease(t,12.35+lag,12.92+lag)
        angle+=(-1)**j*(a*.73+b*.27)*min(41,d*1.32)
        s,q=np.sin(np.deg2rad(angle)),np.cos(np.deg2rad(angle))
        A=size*np.array([[q,-s/.46],[s*.46,q]])
        move=np.array([40+d*(a*.77+b*.23),30+(.09*d*(-1)**j)*a])
        M=np.column_stack([A,move-A@[42.,30.]])
        patch=out[y-30:y+40,x-40:x+90]
        shift=cv.warpAffine(delta,M,(130,70),flags=cv.INTER_CUBIC)
        patch[:]=np.clip(patch+shift*(.72+.035*(j%8)),0,255)
def weather(t):
    # Continuous smooth turnarounds for oscillating wind; never reverse traffic.
    return 2.5-2.47*np.cos(t*.605+.17*np.sin(t*1.43))
def environment():
    sky,branch,river,_,_=prepare()
    def draw(t):
        out=base.copy()
        road(out,t)
        sky(out,t/3)
        branch(out,weather(t))
        q=t%4.45
        river(out,q+.5)
        if q<.5:
            # Crossfade the overlapping ends of the same water take.
            patch=region('river')
            first=out[patch].copy()
            out[patch]=base[patch]
            river(out,q+4.45)
            w=float(ease(q,0,.5))
            out[patch]=cv.addWeighted(first,w,out[patch],1-w,0)
        group(out,t)
        return out
    return draw
def write(preview=False):
    scene=environment()
    if not preview:
        from actors import Cast
        cast=Cast()
    file='v5/clean.mp4' if preview else 'v5c/bg.mp4'
    enc=sp.Popen(('ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1920x1080 -r 25 -i - -c:v libx264 -crf 12 -pix_fmt yuv420p -preset fast '+file).split(),stdin=sp.PIPE)
    for t in T:
        out=scene(t)
        if not preview:cast.draw(out,t)
        enc.stdin.write(out.tobytes())
    enc.stdin.close()
    assert enc.wait()==0
    gain=np.interp(T/3,np.arange(125)/25,np.loadtxt('r2/gain.csv',delimiter=',')[:,2])
    np.savetxt('v5c/gain.txt',gain)
if __name__=='__main__':write('--clean' in sys.argv)
