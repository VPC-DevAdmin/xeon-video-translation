set -eu
mkdir -p revised
bash speech.sh speak.py
bash speech.sh mix.py
bash speech.sh finalqc.py >revised/check.log 2>&1 &
asr=$!
bash lips.sh >revised/lip.log 2>&1
wait "$asr"
for i in {0..4}; do test -s "revised/edit$i.speech.npz"; done
touch revised/passed
