import numpy as np, cv2 as cv, subprocess as sp
g=np.loadtxt('r2/gain.csv',delimiter=',')[:,2]
for k in ['A','B','C']:
    path='r4/result-'+k+'.mp4'
    cap=cv.VideoCapture(path)
    enc=sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','25','-i','-','-i',path,'-map','0:v','-map','1:a','-c:a','copy','-vf','scale=out_color_matrix=bt709','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart','r4/E5-'+k+'.mp4'],stdin=sp.PIPE)
    noise=np.random.default_rng(5).random((1080,1920,1),dtype='f')
    for val in g:
        ok,f=cap.read()
        assert ok
        enc.stdin.write(np.minimum(f*np.float32(val**(1/2.2))+noise,255).astype('uint8').tobytes())
    enc.stdin.close()
    assert enc.wait()==0
