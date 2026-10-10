"""Read-only physical GPU inventory. Run on the XE7740 host, not a GPU remap."""
import argparse
import csv
import io
import json
import subprocess
import time
from pathlib import Path


def capture():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    devices={str(int(index.strip())):uuid.strip() for index,uuid in csv.reader(io.StringIO(raw))}
    if set(devices)!=set(map(str,range(8))):raise ValueError('Capture inventory on the host with all eight GPUs visible')
    return {'captured_unix':time.time(),'gpus':devices,'reserved_indexes':[2]}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.write_text(json.dumps(capture(),indent=2))
