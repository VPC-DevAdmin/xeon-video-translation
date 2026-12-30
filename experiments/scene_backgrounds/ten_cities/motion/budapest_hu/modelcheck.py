"""Validate the full source against the 60 fps track before applying any restoration."""

import json

import cv2 as cv
import numpy as np

from crop import COUNT, FIRST, RATE, SOURCE, center_index, reader

track = json.load(open("track.json"))["track"]
cap = cv.VideoCapture("track.mkv")
pos = -1
with reader(SOURCE, 0, source=True) as read:
    for i in range(COUNT):
        j = center_index(i, RATE) - FIRST
        while pos < j:
            ok, original = cap.read()
            assert ok
            pos += 1
        x, y, score = track[j]
        patch = read()[y : y + 416, x : x + 416]
        assert np.array_equal(patch, original[:, :, ::-1]), (i, j)
    print("checked", COUNT, "frames")
