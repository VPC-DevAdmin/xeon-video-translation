#!/bin/bash
# run.sh TAG : Speaker en->en with the accent recording on the test stack
cd /data/accent-dec20
bash /tmp/p2gm-jobf.sh en /home/user/xeon-video-translation/artifacts/inputs/Speaker-speaking.mp4 > $1.log 2>&1
docker logs -t polyglot2g-backend > backend-$1.log 2>&1
echo done > $1.done
