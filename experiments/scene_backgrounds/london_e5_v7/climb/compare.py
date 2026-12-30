"""Matched-time terrace views, half speed. Include both departure corridors."""
import numpy as np, cv2 as cv, subprocess as sp
caps=[cv.VideoCapture('v7/London-E5-V7-H.mp4'),cv.VideoCapture('v7b/London-E5-V7b-H.mp4')]
for cap in caps:cap.set(1,219)
out=sp.Popen('ffmpeg -loglevel error -y -s 2560x1080 -pix_fmt bgr24 -f rawvideo -r 12.5 -i - -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart v7b/compare.mp4'.split(),stdin=sp.PIPE)
for i in range(219,276):
    frames=[]
    for label,cap in zip(['V7','V7b'],caps):
        ok,f=cap.read()
        assert ok
        roi=np.hstack([f[:,:992],f[:,1632:]])
        roi[:,989:995]=20
        cv.rectangle(roi,(4,4),(208,46),(18,18,18),-1)
        cv.putText(roi,f'{label}   {i/25:.2f}s',(16,33),0,.8,(250,250,250),1,cv.LINE_AA)
        frames.append(roi)
    out.stdin.write(np.hstack(frames).tobytes())
out.stdin.close()
assert not out.wait()
