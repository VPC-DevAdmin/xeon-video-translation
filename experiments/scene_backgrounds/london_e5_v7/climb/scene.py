"""Use the approved 375-frame E5 plate before any bird layers."""
import subprocess as sp
import cv2 as cv
from actors import Cast

def render():
    c=Cast()
    cap=cv.VideoCapture('v5/clean.mp4')
    assert int(cap.get(cv.CAP_PROP_FRAME_COUNT))==375
    enc=sp.Popen('ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1920x1080 -r 25 -i - -c:v libx264 -crf 12 -pix_fmt yuv420p -preset fast v7b/bg.mp4'.split(),stdin=sp.PIPE)
    for i in range(375):
        ok,f=cap.read()
        assert ok
        c.draw(f,i)
        enc.stdin.write(f.tobytes())
    cap.release()
    enc.stdin.close()
    assert enc.wait()==0
if __name__=='__main__':render()
