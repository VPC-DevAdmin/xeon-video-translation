cd /work2
for n in lobby2 square2; do
  [ -f scenes/$n-a.mp4 ] || continue
  ffmpeg -v error -y -i scenes/$n-a.mp4 -filter_complex "trim=start_frame=6,setpts=PTS-STARTPTS,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos,split[f][g];[g]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[r0];[r0]reverse,trim=start_frame=1,setpts=PTS-STARTPTS,reverse[r];[f][r]concat=n=2:v=1" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-ppraw.mp4
  python level.py out/$n-ppraw.mp4 out/$n-pp.mp4
  ffmpeg -v error -y -i out/$n-pp.mp4 -vf "select=eq(n\,60),drawgrid=w=iw:h=ih/10:t=2:c=red@0.6" -frames:v 1 out/chk-$n-grid.jpg
done
