set -eu
base=../cities-motion-NearTram-B-wan26B
mkdir -p Budapest
for a in "$base"/*; do
 name=${a##*/}
 case "$name" in cache|Budapest|__pycache__|study-*.png|*.csv|*.log|*.scene.json|pipeline.json|worker.sha256|trial.txt|Budapest.mp4|track.json|aligned.npy|badge.npy|coverage.npy|skin.npy|wan26_scene.py) continue;; esac
 if [[ ! -e $name ]]; then ln -s "$(realpath --relative-to="$PWD" "$a")" "$name"; fi
done
for name in plate.mp4 defocus.npy; do
  if [[ ! -e Budapest/$name ]]; then ln -s "../$base/Budapest/$name" Budapest/; fi
done
cp "$base"/Budapest/scene.json Budapest/
echo NearTram-B-wan26B >trial.txt
sed 's/if not sd or not 175 <= job.frame26-START < 300:/if not sd:/' "$base"/wan26_scene.py >wan26_scene.py
