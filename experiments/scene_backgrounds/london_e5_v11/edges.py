"""Display pre-optics V11C against bright, middle and dark mattes."""
from compare import label,save,d
import cv2 as cv
import numpy as np

for frame in [120,311,400,668]:
    rows=[]
    for text,key in [('V9E','control-V11A'),('V11C','V11C'),('White','white-V11C'),('Gray','gray-V11C'),('Black','black-V11C')]:
        f=d/'check'/f'{key}-{frame}.png'
        if not f.exists():
            continue
        im=cv.imread(str(f))
        tile=np.hstack([im[212:446,1188:1480],im[461:695,1418:1675],im[728:962,1560:1760],im[726:960,920:1120]])
        rows.append(label(cv.copyMakeBorder(tile,0,0,86,0,cv.BORDER_CONSTANT,value=(20,22,22)),text))
    if rows:
        save('edges' if frame==120 else f'edges-{frame}',np.vstack(rows))
