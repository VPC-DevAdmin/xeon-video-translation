cd /work2
for n in street atrium; do
  echo == $n
  ffmpeg -v error -y -i scenes/$n-c.mp4 -i scenes/$n-d.mp4 -filter_complex "[1:v]trim=start_frame=1:end_frame=80,setpts=PTS-STARTPTS[b];[0:v]split[a0][a1];[a1]trim=end_frame=4,setpts=PTS-STARTPTS[w];[a0][b][w]concat=n=3:v=1,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,trim=end_frame=250,scale=1920:1080:flags=lanczos" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-loop4raw.mp4
  python sharp.py out/$n-loop4raw.mp4 /tmp/x.mp4 | grep before
  python level.py out/$n-loop4raw.mp4 out/$n-loop4.mp4
  python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-loop4.mp4 out/parth-$n-graded-v4.mp4 graded
  ffmpeg -v error -y -i out/$n-loop4.mp4 -vf "select=eq(n\,2)+eq(n\,110)+eq(n\,140)+eq(n\,247),crop=640:560:0:0,tile=4x1" -frames:v 1 out/chk-$n-loop4.jpg
  ffmpeg -v error -y -i out/parth-$n-graded-v4.mp4 -vf "select=eq(n\,2)+eq(n\,110)+eq(n\,140)+eq(n\,247),scale=640:-1,tile=4x1" -frames:v 1 out/chk-$n-v4.jpg
done
