# Budapest Wan 22 palace windows

Use 21Mix for quay traffic and 19A for focus. The 21Mix facade treatment
added a fixed warm RGB vector to large regions. On already warm windows
and neutral stone this produced different color shifts. Wan 22 sets that
contribution to zero, disables 20A's room changes, and retains the bridge
traffic and atmospheric motion in 20B and 20C.

Both 22 renders use the same 5 seconds after the tram, 4 s inclusive
through 9 s exclusive. Control omits the window changes. Mix varies eleven
existing window sources independently. The steady bridge floodlights, dome
stonework, lamps, road motion and atmosphere are common to both clips.
The windows are above the source region for the inherited water reflections.

## Processing

1. In registered space after the 17Mix highlight grade, find the local
   brightness peak within a few pixels of each seed. Estimate the surround
   from dimmer edges, keep the luminous component containing the peak of
   the warm excess and limit its optical falloff to a three-pixel kernel
   radius. Hold these weights fixed across all frames.
2. Apply one smooth envelope to each opening. Strength scales with local
   contrast. Apply the same scalar to all channels of a pixel in the
   graded plate and limit it by the brightest channel. This preserves
   channel ratios before rounding. The later common finish, chroma
   subsampling and delivery codec can still change measured ratios.
3. Preserve the tram, speaker, lens, camera and grain order. Keep the
   window timing cache independent of the inherited 20Mix state, since a
   source frame may reuse the previous 24 Hz motion sample.
4. Use the inherited 21 writer to export 120 frames from the full source
   history. The effects are only scheduled for this cut.

## Run and verify

Keep the archived 21Mix worker and its linked assets intact. Place
motion_near.py, wan22_scene.py and render_wan22.sh into fresh sibling
workers cities-motion-NearTram-B-wan22Control and cities-motion-NearTram-B-wan22Mix.
Run `bash render_wan22.sh GPU_INDEX` in each. Run CPU tests with
`python -m unittest check_wan18 check_wan20 check_wan21 check_wan22`
in the project motion environment.

Collect Budapest.mp4, worker.sha256, Budapest.scene.json, pipeline.json,
the CSVs, log and job sources under wan-b-22/{Control,Mix} beside wan-b-21.
Run review_wan22.py with wan-b-22 as working directory. Check full frames
first, then the two synchronized comparisons. The control isolates differences
from the new window pass. The prior version includes both 20A and 21Mix.

The results.json arrays compare 21Mix and 22Mix, in that order, against
22Control. Values summarize all 120 matched delivery frames. The regional
measurements include the dome, wings, bridge pier, traffic and face. Window
patches are 9 × 9 pixels centered on registered pre-camera coordinates.
The shared camera moves the underlying image slightly inside each patch.
Peak absolute luma difference and its range use 8-bit Rec. 709 weights.
The color metric is the peak relative error of the region's mean R/B ratio
in percent. It is a proxy for color shift, not a full perceptual metric.

For the final inspection watch the full shot first. In the palace close-up
look immediately right of the dome at 1.4 s, near the left edge at 3.4 s
and in the upper row of the right wing at 4.7 s. Use the control to
distinguish a window from the original camera movement and the city haze.

After review_wan22.py, run palace_wan22.py from the same directory for
the stacked 2× palace detail with original timing and sound.
