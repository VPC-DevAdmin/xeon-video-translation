cd /work2; n=square4
ffmpeg -v error -y -i scenes/$n-a.mp4 -i scenes/$n-x1.mp4 -i scenes/$n-x2.mp4 -i scenes/$n-br.mp4 -filter_complex "[0:v]trim=start_frame=6,setpts=PTS-STARTPTS[a];[1:v]trim=start_frame=1,setpts=PTS-STARTPTS[b];[2:v]trim=start_frame=1,setpts=PTS-STARTPTS[c];[3:v]trim=start_frame=1:end_frame=80,setpts=PTS-STARTPTS[d];[a][b][c][d]concat=n=4:v=1,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-loop20raw.mp4
python level.py out/$n-loop20raw.mp4 out/$n-loop20.mp4
ffmpeg -v error -y -i out/$n-loop20.mp4 -vf "crop=1067:600:426:480,scale=1920:1080:flags=bicubic,gblur=sigma=3.5" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-rf.mp4
python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-rf.mp4 out/parth-$n-v11.mp4 graded
ffmpeg -v error -y -i out/parth-$n-v11.mp4 -vf "select=eq(n\,100)+eq(n\,300)+eq(n\,430)+eq(n\,470)+eq(n\,494)+eq(n\,640),scale=960:-1,tile=3x2" -frames:v 1 out/chk-$n-v11.jpg
