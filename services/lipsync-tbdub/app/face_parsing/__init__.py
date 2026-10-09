"""BiSeNet architecture reused from this project's LatentSync face parser.

model.py and resnet.py were copied from latentsync_driver/face_parsing at
e88f45c. That implementation is adapted from MuseTalk (MIT). The sole backbone
change allows a complete checkpoint to be loaded without redundant pretraining.
"""
from .model import BiSeNet
