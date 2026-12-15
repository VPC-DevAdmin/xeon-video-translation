cd /work2
for n in street atrium; do
  echo == $n; python soft.py out/$n-loop4raw.mp4 out/$n-loop.mp4 out/$n-loop6.mp4 7 | grep -v extra
  python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-loop6.mp4 out/parth-$n-graded-v6.mp4 graded
  ffmpeg -v error -y -i out/parth-$n-graded-v5.mp4 -i out/parth-$n-graded-v6.mp4 -filter_complex "[0:v]select=eq(n\,640),crop=1100:620:410:40[x];[1:v]select=eq(n\,640),crop=1100:620:410:40[y];[x][y]hstack" -frames:v 1 out/chk-$n-v6.jpg
done
