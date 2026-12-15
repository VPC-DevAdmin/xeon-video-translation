cd /work2
# reframe NAME ZOOM HORIZON_Y(0-1 in scene) EYE_Y(0-1 in output): zoom into the scene like a longer lens and put its horizon near the speaker eye line
reframe() { n=$1; z=$2; yh=$3; ye=$4
  read w h y <<<$(python -c "z=$z;w=int(1920/z)//2*2;h=int(1080/z)//2*2;y=int($yh*1080-$ye*h);print(w,h,max(0,min(y,1080-h)))")
  x=$(( (1920 - w) / 2 )); echo "$n crop ${w}x${h} at $x,$y"
  ffmpeg -v error -y -i out/$n-pp.mp4 -vf "crop=$w:$h:$x:$y,scale=1920:1080:flags=bicubic" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-rf.mp4
  python comp.py src/parth-gu.mp4 out/parth-alpha.mkv out/$n-rf.mp4 out/parth-$n-v9.mp4 graded
  ffmpeg -v error -y -i out/parth-$n-v8.mp4 -i out/parth-$n-v9.mp4 -filter_complex "[0:v]select=eq(n\,640),scale=1200:-1[x];[1:v]select=eq(n\,640),scale=1200:-1[y];[x][y]hstack" -frames:v 1 out/chk-$n-v9.jpg
}
reframe pavement 1.65 0.555 0.27
reframe lobby 1.72 0.57 0.27
