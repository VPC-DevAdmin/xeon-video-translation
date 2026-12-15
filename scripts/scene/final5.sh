cd /work2
for n in street atrium; do
  echo == $n; python soft.py out/$n-loop4raw.mp4 out/$n-loop.mp4 out/$n-loop5.mp4 7
  python sharp.py out/$n-loop5.mp4 /tmp/x.mp4 | grep before
  python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-loop5.mp4 out/parth-$n-graded-v5.mp4 graded
  ffmpeg -v error -y -i out/parth-$n-graded-v5.mp4 -vf "select=eq(n\,2)+eq(n\,110)+eq(n\,140)+eq(n\,247),scale=640:-1,tile=4x1" -frames:v 1 out/chk-$n-v5.jpg
done
