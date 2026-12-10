import json, sys, cv2, numpy as np
r = np.array(json.load(open("/work/trailer/refs/p/track.json"))); cap = cv2.VideoCapture("/work/in/IMG_8698.mov")
W = {"front": (10.2, 11.6), "front2": (20.0, 21.4), "right45": (2.8, 4.2), "left45": (7.8, 9.2), "right20": (1.3, 2.0), "left20": (6.6, 7.3), "smirk": (22.0, 23.4)}
for n, (a, b) in W.items():
    m = (r[:, 0] / 30 >= a) & (r[:, 0] / 30 <= b); idx = np.nonzero(m)[0]; j = idx[np.argmax(r[idx, 4])]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(r[j, 0])); _, f = cap.read(); cv2.imwrite(f"/work/trailer/refs/p/{n}.png", f)
    print(n, "t=%.2f yaw %.3f mouth %.3f sharp %.0f" % (r[j, 0] / 30, r[j, 1], r[j, 3], r[j, 4]))
