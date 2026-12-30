"""Check contact, scale and occlusion against the 85 percent presenter matte."""
import cv2 as cv,numpy as np,sys
from actors import Cast
cast=Cast()
alpha=cv.VideoCapture('../../kawaguchi-v4/inputs/parth-alpha-85.mkv')
alpha.set(1,437)
fg=cv.VideoCapture('v5/original.mp4')
bg=cv.VideoCapture('v5/clean.mp4')
frames=set(map(int,sys.argv[1:]))
for n in range(max(frames)+1):
    for v in (alpha,fg,bg):assert v.grab()
    if n not in frames:continue
    a,f,b=[v.retrieve()[1] for v in (alpha,fg,bg)]
    cast.draw(b,n)
    a=a[:,:,:1].astype('f')/255
    frame=f*a+cv.GaussianBlur(b,(0,0),1.45)*(1-a)
    cv.imwrite(f'v7b/proof{n}.jpg',cv.resize(frame.astype('uint8'),(960,540),interpolation=cv.INTER_AREA))
