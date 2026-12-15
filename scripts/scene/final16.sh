cd /work2; n=river6
ins="-i scenes/$n-a.mp4"; fc="[0:v]trim=start_frame=6,setpts=PTS-STARTPTS[v0];"; lab="[v0]"
for k in 1 2 3 4 5 6 7 8 9; do ins="$ins -i scenes/$n-x$k.mp4"; fc="$fc[$k:v]trim=start_frame=1,setpts=PTS-STARTPTS[v$k];"; lab="$lab[v$k]"; done
ffmpeg -v error -y $ins -filter_complex "$fc${lab}concat=n=10:v=1,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-longraw.mp4
python level.py out/$n-longraw.mp4 out/$n-long.mp4
ffmpeg -v error -y -i out/$n-long.mp4 -vf "crop=1280:720:320:285,scale=1920:1080:flags=bicubic" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-rf.mp4
python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-rf.mp4 out/parth-$n-v12.mp4 graded
ffmpeg -v error -y -i out/parth-$n-v12.mp4 -vf "select=eq(n\,50)+eq(n\,300)+eq(n\,500)+eq(n\,750)+eq(n\,1000)+eq(n\,1200),scale=960:-1,tile=3x2" -frames:v 1 out/chk-$n-v12.jpg
ffprobe -v error -show_entries format=duration -of csv=p=0 out/$n-rf.mp4 out/parth-$n-v12.mp4 2>&1; ffprobe -v error -show_entries format=duration -of csv=p=0 out/parth-$n-v12.mp4
