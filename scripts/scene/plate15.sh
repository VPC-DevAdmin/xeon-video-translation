cd /work2; n=square3
ffmpeg -v error -y -i scenes/$n-a.mp4 -i scenes/$n-x1.mp4 -i scenes/$n-x2.mp4 -filter_complex "[0:v]trim=start_frame=6,setpts=PTS-STARTPTS[a];[1:v]trim=start_frame=1,setpts=PTS-STARTPTS[b];[2:v]trim=start_frame=1,setpts=PTS-STARTPTS[c];[a][b][c]concat=n=3:v=1,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-long15raw.mp4
python level.py out/$n-long15raw.mp4 out/$n-long15.mp4
