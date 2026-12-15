cd /work2
python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/street-loop7.mp4 out/t-v8.mp4 graded
ffmpeg -v error -y -i src/parth-gu.mp4 -i out/parth-street-graded-v7.mp4 -i out/t-v8.mp4 -filter_complex "[0:v]select=eq(n\,640),crop=900:900:510:60[s];[1:v]select=eq(n\,640),crop=900:900:510:60[x];[2:v]select=eq(n\,640),crop=900:900:510:60[y];[s][x][y]hstack=inputs=3,scale=2400:-1" -frames:v 1 out/chk-v8.jpg
python - <<"PY"
import cv2
for p in ["src/parth-gu.mp4", "out/parth-street-graded-v7.mp4", "out/t-v8.mp4"]:
    c = cv2.VideoCapture("/work2/" + p); c.set(1, 640); f = c.read()[1]
    print(p, "sweater patch BGR", f[700:760, 800:1000].reshape(-1, 3).mean(0).round(1), "left cheek BGR", f[330:370, 880:920].reshape(-1, 3).mean(0).round(1))
PY
