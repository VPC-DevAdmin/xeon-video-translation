set -eu
for a in Korzo.png line2.json passC-a.mp4 passC.json exitD-a.mp4 exitD.json; do
  if [[ ! -e "$a" ]]; then ln -s ../cities-motion-NearTram-B-wan26B/"$a" .; fi
done
