cd /work2
for n in street atrium; do
  python level.py out/$n-loop.mp4 out/$n-loop2.mp4
  for m in paste graded; do python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-loop2.mp4 out/parth-$n-$m-v2.mp4 $m; done
  ffmpeg -v error -y -i out/$n-loop2.mp4 -vf "select=eq(n\,120)+eq(n\,135)+eq(n\,249)+eq(n\,0),tile=4x1,scale=2400:-1" -frames:v 1 out/chk-$n-loop2.jpg
done
python - <<"PY"
import cv2, numpy as np
for n in ["street", "atrium"]:
    c = cv2.VideoCapture(f"/work2/out/parth-{n}-graded-v2.mp4"); y = []
    while len(y) < 520:
        ok, f = c.read()
        if not ok: break
        y.append(f[:, :300].mean())            # left strip: background only
    y = np.array(y); print(n, "composite background strip: luma min %.1f max %.1f, largest step %.2f" % (y.min(), y.max(), np.abs(np.diff(y)).max()))
PY
