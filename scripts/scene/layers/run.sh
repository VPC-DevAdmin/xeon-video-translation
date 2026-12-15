cd /work2
python layers/build.py
for s in s1 s2 s3; do
ffmpeg -v error -y -i layers/$s.mp4 -vf "minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos,crop=1280:720:320:285,scale=1920:1080:flags=bicubic" -c:v libx264 -crf 12 -pix_fmt yuv420p out/river-$s-rf.mp4
python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/river-$s-rf.mp4 out/parth-river-layers-$s.mp4 graded
ffmpeg -v error -y -i out/parth-river-layers-$s.mp4 -vf "select=eq(n\,50)+eq(n\,200)+eq(n\,320)+eq(n\,500)+eq(n\,800)+eq(n\,1200),scale=960:-1,tile=3x2" -frames:v 1 out/chk-layers-$s.jpg
ffmpeg -v error -y -i layers/$s.mp4 -vf "select=eq(n\,60)+eq(n\,205)+eq(n\,400)+eq(n\,700),scale=1280:-1,tile=2x2" -frames:v 1 out/chk-layers-$s-plate.jpg
echo done $s
done
