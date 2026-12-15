cd /work2
for n in street atrium; do
  echo == $n; python sharp.py out/$n-loop.mp4 out/$n-loop-s.mp4 | grep after; python level.py out/$n-loop-s.mp4 out/$n-loop3.mp4
  python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-loop3.mp4 out/parth-$n-graded-v3.mp4 graded
  ffmpeg -v error -y -i out/$n-loop3.mp4 -vf "select=eq(n\,110)+eq(n\,140)+eq(n\,245)+eq(n\,20),crop=640:560:0:0,tile=4x1" -frames:v 1 out/chk-$n-loop3.jpg
done
