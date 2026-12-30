"""Exercise the mixed window response before camera, grain and encoding."""
import unittest

import numpy as np

from wan25_scene import Full25, LATE, PANES, Study25, Y, measure, relight, rooms


def test_window():
    # A blurred warm source over neutral masonry. Reproduce the most
    # negative simultaneous 24B + 23A exposure at the last opening.
    x, y = 710, 134
    table = list(rooms())
    clocks = [r[-1] for r in table if r[-1] is not None]
    assert sorted(clocks) == list(range(len(PANES)))
    assert len(set(r[:2] for r in table)) == len(table)
    yy, xx = np.ogrid[:480,:1920]
    light = np.exp(-.5*((xx-x)**2/26+(yy-y)**2/46))
    plate = np.rint(112+light[...,None]*[123,86,18]).astype('uint8')
    profiles = list(measure(plate))
    centers = []
    for strength in np.linspace(0, .265, 16):
        frame = plate.copy()
        relight(frame, profiles, [strength*p[-1] for p in PANES])
        np.testing.assert_array_equal(frame[light < .001], plate[light < .001])
        cross = frame[y, x-16:x+17] @ Y
        assert np.diff(cross[:17]).min() >= -1
        assert np.diff(cross[16:]).max() <= 1
        assert cross.min() >= 111 and cross[16] > 125
        centers.append(cross[16])
    assert np.diff(centers).max() <= 1 and centers[0]-centers[-1] > 15
    print("Core range", round(float(min(centers)),1), round(float(max(centers)),1))


class TestFullTake(unittest.TestCase):
    def test_radiance(self):
        test_window()

    def test_schedules(self):
        short, full = (object.__new__(cls) for cls in (Study25, Full25))
        full.strength = short.strength = .265
        self.assertEqual(full.interval, (0, 15))
        self.assertEqual(short.interval, (4, 9))
        self.assertTrue(set(LATE) <= {p[:2] for p in PANES})
        values = np.array([full.events(n) for n in range(360)])
        np.testing.assert_array_equal(values[96:216], [short.events(n) for n in range(96,216)])
        self.assertLessEqual(abs(values).max(), full.strength)
        self.assertLess(abs(np.diff(values,axis=0)).max(), .02)
        self.assertTrue(np.all(abs(values[240:]).max(axis=1) > .01))

    def test_quay_travel(self):
        from wan21_scene import traffic, occlusion, ROAD, CARS
        road=np.ones((540,1920,3),'f')[ROAD]*96
        grid=occlusion()
        for start in (95, 215, 322):
            before = dict((i,x) for i,x,_ in traffic(start/24,grid,road,1,2.82)[1])
            after = dict((i,x) for i,x,_ in traffic((start+1)/24,grid,road,1,2.82)[1])
            self.assertTrue(before.keys() & after.keys())
            for i in before.keys() & after.keys():
                self.assertAlmostEqual((after[i]-before[i])*24,CARS[i][1])


if __name__ == "__main__":
    unittest.main()
