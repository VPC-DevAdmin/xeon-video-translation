cd /work2; n=square3
ffmpeg -v error -y -i scenes/$n-a.mp4 -filter_complex "trim=start_frame=6,setpts=PTS-STARTPTS,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos,split[f][g];[g]reverse,trim=start_frame=1,setpts=PTS-STARTPTS[r0];[r0]reverse,trim=start_frame=1,setpts=PTS-STARTPTS,reverse[r];[f][r]concat=n=2:v=1" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-ppraw.mp4
python level.py out/$n-ppraw.mp4 out/$n-pp.mp4
ffmpeg -v error -y -i out/$n-pp.mp4 -vf "crop=1422:800:60:150,scale=1920:1080:flags=bicubic" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-rf.mp4
python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-rf.mp4 out/parth-$n-v10.mp4 graded
ffmpeg -v error -y -i out/parth-$n-v10.mp4 -vf "select=eq(n\,100)+eq(n\,640),scale=1200:-1,tile=2x1" -frames:v 1 out/chk-$n-v10.jpg
