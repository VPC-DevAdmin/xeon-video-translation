"""Make portrait variants with the lips slightly parted (LivePortrait lip retargeting).

    python parted_portrait.py --image portrait.png --out dir --lips 0.15,0.3

Run in the FlashHead/LivePortrait image with /service/app on PYTHONPATH (app.pose)."""
import argparse, json
from pathlib import Path
import cv2, numpy as np
from app import pose

a = argparse.ArgumentParser(); a.add_argument("--image", required=True); a.add_argument("--out", required=True); a.add_argument("--lips", default="0.15,0.3")
args = a.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
pipeline = pose._load()
eye, lip = pipeline.init_retargeting_image(2.3, 0, 0, args.image)
print(json.dumps({"source_eye_ratio": float(np.asarray(eye).ravel()[0]), "source_lip_ratio": float(np.asarray(lip).ravel()[0])}))
for target in [float(x) for x in args.lips.split(",")]:
    _, rgb = pipeline.execute_image_retargeting(eye, target, 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
                                                 args.image, 2.3, True, True)
    path = out / f"portrait-lips{target}.png"
    cv2.imwrite(str(path), cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2BGR))
    print(json.dumps({"lip_ratio": target, "file": str(path), "shape": list(np.asarray(rgb).shape)}))
