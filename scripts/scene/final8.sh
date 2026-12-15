cd /work2
for n in street atrium; do
  echo == $n; python soft3.py out/$n-loop4raw.mp4 out/$n-depth.npy out/$n-loop.mp4 out/$n-loop7.mp4 13
  python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-loop7.mp4 out/parth-$n-graded-v7.mp4 graded
  ffmpeg -v error -y -i out/parth-$n-graded-v6.mp4 -i out/parth-$n-graded-v7.mp4 -filter_complex "[0:v]select=eq(n\,640),scale=1280:-1[x];[1:v]select=eq(n\,640),scale=1280:-1[y];[x][y]hstack" -frames:v 1 out/chk-$n-v7.jpg
done
