cd /work2
for n in pavement lobby; do
  echo == $n
  # drop the first 6 frames (the generator settles its exposure there), retime to 25 fps, then play forward and back: a loop with no join between two renders
  ffmpeg -v error -y -i scenes/$n-a.mp4 -filter_complex "trim=start_frame=6,setpts=PTS-STARTPTS,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos,split[f][g];[g]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[r0];[r0]reverse,trim=start_frame=1,setpts=PTS-STARTPTS,reverse[r];[f][r]concat=n=2:v=1" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-ppraw.mp4
  python level.py out/$n-ppraw.mp4 out/$n-pp.mp4
  python sharp.py out/$n-pp.mp4 /tmp/x.mp4 | grep "before medium"
  python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-pp.mp4 out/parth-$n-v8.mp4 graded
  ffmpeg -v error -y -i scenes/$n-a.mp4 -vf "select=eq(n\,6)+eq(n\,43)+eq(n\,80),scale=800:-1,tile=3x1" -frames:v 1 out/chk-$n-scene.jpg
  ffmpeg -v error -y -i out/parth-$n-v8.mp4 -vf "select=eq(n\,100)+eq(n\,640),scale=1200:-1,tile=2x1" -frames:v 1 out/chk-$n-v8.jpg
done
