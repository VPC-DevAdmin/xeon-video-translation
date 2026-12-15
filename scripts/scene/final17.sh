cd /work2; n=river6
ffmpeg -v error -y -i scenes/$n-a.mp4 -i scenes/$n-x1.mp4 -i scenes/$n-x2.mp4 -i scenes/$n-x3.mp4 -filter_complex "[0:v]trim=start_frame=6,setpts=PTS-STARTPTS[a];[1:v]trim=start_frame=1,setpts=PTS-STARTPTS[b];[2:v]trim=start_frame=1,setpts=PTS-STARTPTS[c];[3:v]trim=start_frame=1,setpts=PTS-STARTPTS[d];[a][b][c][d]concat=n=4:v=1,trim=end_frame=308,setpts=if(lt(T\,9)\,T\,9+(T-9)*4)/TB,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-slowraw.mp4
python level.py out/$n-slowraw.mp4 out/$n-slow.mp4
ffmpeg -v error -y -i out/$n-slow.mp4 -vf "crop=1280:720:320:285,scale=1920:1080:flags=bicubic" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-rf2.mp4
python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-rf2.mp4 out/parth-$n-v13.mp4 graded
ffmpeg -v error -y -i out/parth-$n-v13.mp4 -vf "select=eq(n\,300)+eq(n\,301)+eq(n\,302)+eq(n\,700)+eq(n\,703)+eq(n\,1200),scale=960:-1,tile=3x2" -frames:v 1 out/chk-$n-v13.jpg
ffprobe -v error -show_entries format=duration -of csv=p=0 out/$n-rf2.mp4; ffprobe -v error -show_entries format=duration -of csv=p=0 out/parth-$n-v13.mp4
