cd /work2; n=river6
ffmpeg -v error -y -i scenes/$n-a.mp4 -vf "trim=start_frame=6,setpts=PTS-STARTPTS,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos,crop=1280:720:320:285,scale=1920:1080:flags=bicubic" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-try.mp4
python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-try.mp4 out/parth-$n-try.mp4 graded
ffmpeg -v error -y -i out/parth-$n-try.mp4 -vf "select=eq(n\,10)+eq(n\,100),scale=1200:-1,tile=2x1" -frames:v 1 out/chk-$n-try.jpg
ffmpeg -v error -y -i out/parth-$n-try.mp4 -t 4.6 -c copy out/parth-$n-first5s.mp4
