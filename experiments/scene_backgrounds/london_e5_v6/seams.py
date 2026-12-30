import cv2 as cv,numpy as np
cap=cv.VideoCapture('v6/London-E5-V6.mp4')
sets=[([90,93,97,100,104],300,540),([132,135,137,141,148],518,552),([163,164,165,166,168],668,545),([210,211,212,213,214],493,555),([243,245,246,247,249],799,879),([290,292,293,294,295],660,949)]
rows=[]
for times,x,y in sets:
    row=[]
    for i in times:
        cap.set(1,i)
        ok,f=cap.read()
        assert ok
        row.append(f[y-130:y+35,x-144:x+144])
    rows.append(np.hstack(row))
cv.imwrite('v6/seams.jpg',np.vstack(rows))
