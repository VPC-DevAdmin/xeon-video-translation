#!/bin/bash
# Container main process: keeps draining the trailer queue; exits (container restarts) if the GPU is lost.
WID=${WID:-$(hostname)}; R=/work/trailer; mkdir -p $R/{jobs/qie,jobs/i2v,jobs/t2v,stills,clips,claims,failed,logs}
cd $R
while true; do
  if ! nvidia-smi >/dev/null 2>&1; then echo "$(date) $WID GPU lost, exiting for restart" >> $R/logs/$WID.log; sleep 20; exit 1; fi
  for k in qie i2v t2v; do
    python /work/trailer/worker.py $k $WID >> $R/logs/$WID.log 2>&1
  done
  date +%s > $R/logs/$WID.alive
  sleep 30
done
