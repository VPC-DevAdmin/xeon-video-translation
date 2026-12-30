set -eu
truncate -s 9331200000 city.rgb
pids=()
for i in {0..9}; do
  bash worker.sh city60.py $((150*i)) $((150*i+150)) >city-$i.log 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
touch city.done
