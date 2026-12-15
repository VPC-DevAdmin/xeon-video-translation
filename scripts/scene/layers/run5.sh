cd /work2
python layers/build.py
s=s3
ffmpeg -v error -y -i layers/$s.mp4 -vf "minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos,crop=1280:720:320:285,scale=1920:1080:flags=bicubic" -c:v libx264 -crf 12 -pix_fmt yuv420p out/river-$s-rf.mp4
python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/river-$s-rf.mp4 out/parth-river-layers-s3d.mp4 graded
ffmpeg -v error -y -i layers/$s.mp4 -vf "select=between(n\,636\,659)*not(mod(n\,2)),crop=330:50:760:288,scale=iw*3:-1,tile=2x6" -frames:v 1 out/chk-layers-s3d-bridge.jpg
python layers/check.py
