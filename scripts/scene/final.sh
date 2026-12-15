cd /work2
for n in street atrium; do
  ./loop.sh $n
  for m in paste graded; do python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-loop.mp4 out/parth-$n-$m.mp4 $m; done
  ffmpeg -v error -y -i out/parth-$n-paste.mp4 -i out/parth-$n-graded.mp4 -filter_complex "[0:v]scale=960:540[x];[1:v]scale=960:540[y];[x][y]hstack" -map 0:a -c:a copy -c:v libx264 -crf 18 -pix_fmt yuv420p out/parth-$n-side-by-side.mp4
  ffmpeg -v error -y -i out/parth-$n-graded.mp4 -vf "select=eq(n\,100)+eq(n\,248)+eq(n\,251)+eq(n\,700),crop=1200:1000:360:40,tile=4x1,scale=2400:-1" -frames:v 1 out/chk-$n-final.jpg
  ffmpeg -v error -y -i out/$n-loop.mp4 -vf "select=eq(n\,0)+eq(n\,124)+eq(n\,160)+eq(n\,200)+eq(n\,249),tile=5x1,scale=2400:-1" -frames:v 1 out/chk-$n-loop.jpg
done
