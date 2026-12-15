cd /work2; n=lobby2
ffmpeg -v error -y -i scenes/$n-a.mp4 -filter_complex "trim=start_frame=6,setpts=PTS-STARTPTS,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos,split[f][g];[g]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[r0];[r0]reverse,trim=start_frame=1,setpts=PTS-STARTPTS,reverse[r];[f][r]concat=n=2:v=1" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-ppraw.mp4
python level.py out/$n-ppraw.mp4 out/$n-pp.mp4
python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-pp.mp4 out/parth-$n-v9a.mp4 graded
ffmpeg -v error -y -i out/$n-pp.mp4 -i out/parth-$n-v9a.mp4 -filter_complex "[0:v]select=eq(n\,60),scale=1200:-1[x];[1:v]select=eq(n\,640),scale=1200:-1[y];[x][y]hstack" -frames:v 1 out/chk-$n.jpg
