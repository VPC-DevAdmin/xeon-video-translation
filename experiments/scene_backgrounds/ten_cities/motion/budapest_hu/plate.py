from motion_near import COUNT, START, Path, cv, np, reader
from wan16_scene import Hillside
from wan17_study import Plate17
from wan18_study import bank18
from wan26_scene import Study26

print("source", START, COUNT)
cv.setNumThreads(4)
optics, grade16, grade17 = Study26("B"), Hillside(), Plate17("Mix")
out = np.memmap("clean.raw", mode="w+", dtype="uint8", shape=(375, 1080, 1920, 3))
with reader(Path("Budapest/plate.mp4")) as read:
    for i in range(375):
        n = int((i + 0.5) * 24 / 25)
        a = optics(read(), n)
        b = grade17(bank18(a, grade16(a)), n)
        out[i] = optics.windows(b, n)
        if not i % 50:
            print(i)
out.flush()
optics.verify()
Path("plate.done").touch()
