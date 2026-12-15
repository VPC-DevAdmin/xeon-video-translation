# Making the presenter look filmed on location

**Target** — people viewing the finished translation should find the presenter as believable as someone filmed at that location. The same person, voice timing, expressions, hands and wardrobe must survive. Test believability against real footage. A perfect score from the person making the composite cannot establish it.

**Review rule** — [assess every image and clip](realism-review.md) before presenting it as an improvement. Report the most visible giveaway, where it occurs, what works, the confidence of the diagnosis and the next controlled test. Keep the best previous version if a revision loses. Apply the same standard to supplied images and our own renders.

## Where we are

The [indoor implementation](indoor-plan.md) is on the branch. The sunny clothing response and two courtyard camera views are local experiments. Preserve their recipes and results as controls before generalizing the [matched renderer](matched/). The most convincing framing so far is Trees. It still reads as a composite.

The previous camera test deliberately kept the light fixed as the view changed. Trees used a 132° yaw, level projection, 40° horizontal field of view and horizon at row 249 of 1080. The lighting used 111° yaw and −1° pitch. The 21° yaw difference is known. Its perceptual importance is untested. Lawn used 111°, level, 44° and row 268. These camera settings are visual estimates.

## First experiment — a speaker in open shade

Use Trees at 1920×1080, frames 150–349 of the translated take. Keep the exact plate, matte, crop, timing, audio, encoder and grain seed. Keep G10 at 30% strength and ±0.10 stop for its directional skin correction. Keep the separate E spill correction fixed. Save a locked face reference for fidelity checks.

| Version | Change from previous version | What to inspect |
|---|---|---|
| A | Replay the existing Trees experiment, including its fixed lighting | Confirm matching inputs and foreground before changing the renderer. |
| B | Use the plate's camera transform for both the panorama and the clothing light | Does the upper-right light read consistently on the hair, shoulders and collar? |
| C | Keep B's orientation and occlude the direct sun at the presenter. Keep diffuse sky, nearby surfaces and the lit lawn. | Does the existing soft face now belong under the trees? Does the sweater still have shape? |
| D | From the better of B and C, add measured low-frequency RGB bounce on fabric and hair only | Does the subject fit the setting without a colored fringe or a shift in skin tone? |

Render stills at 0.0, 2.2, 4.0, 5.6 and 7.92 seconds, then the full eight seconds for the strongest candidates. Include the least convincing frame. Compare unlabeled at normal size first. If alignment barely changes perception, record that outcome. If shade wins, keep the direct-sun case as a separate lighting problem. If both fail, inspect the original speaker footage and an actual shaded portrait before increasing facial adjustments.

## Implementation sequence

### 1. Make the camera and environment agree

- Introduce a scene description alongside [composite.py](matched/composite.py). Store panorama and plate identities, projection, mirror convention, yaw, pitch, field of view, crop, horizon, exposure, white balance, subject position and sun visibility. Separate the crop from the physical camera rotation. Keep a prepared background's projection metadata with it.
- Use one transform in [media.py](matched/media.py), [light.py](matched/light.py) and the clothing pass. Replace the hard-coded lamp or sun vector with the transformed light direction. A bright test point in a synthetic panorama and a shaded sphere must agree on screen side and elevation after mirroring and rotation. Flag incompatible background and lighting poses unless a comparison explicitly freezes one.
- Check horizon against vanishing lines, camera height and known object sizes. The speaker's eye line is a starting estimate. Match lens perspective before adjusting blur. For the restaurant use door frames, the brick courses and table heights. Keep the preferred indoor G10 lighting as the reference.
- For new recordings, save lens and camera height, distance, exposure, white balance, an empty frame and a neutral reference when available. For existing clips, label unknowns and retain alternatives. Favor environments the source lighting can plausibly support.

**Advance when** the camera tests pass and a reviewer can describe a plausible camera position, subject distance and source of light for each view.

### 2. Remove conflicting light cues and preserve the performance

- Verify color conversion with gray ramps and color patches. Document the transfer function used for source, HDR lighting, display plate and delivery. The current power of 2.2 is an approximation. Keep the illumination panorama linear and separate from the tone-mapped background.
- Estimate broad source illumination from stable areas across the shot. Test removing only the supported portion of source shading before adding target light. Preserve pores, creases and knitted texture. Never synthesize facial pixels or introduce a second jaw, nose or collar shadow.
- The current [lighting fit](matched/light.py) compresses bright sources and uses luminance. Separate the sun from the diffuse sky and ground before fitting RGB spherical harmonics. Account for the sun only once. Use surface orientation and a visibility estimate for direct light. Where occlusion is uncertain, stay with diffuse light. Distinguish shadow under the chin from shadow cast onto a visible surface. Add cast shadows only where a receiver is known.
- Keep `locked` as the safe fallback. Compare G10 with locked on the same shot. Retain the original eyes, mouth, teeth, contours and hand shape. Use color correction on skin only where supported by the source spill estimate. Check skin in different complexions and at the wrists, neck and ears. Green surroundings alone do not establish a need for green skin.
- If direct sunlight needs hard shadows that cannot be recovered from the available geometry and exposure, choose a compatible view or capture a better source. Do not invent face detail to rescue it.

**Advance when** source and output match in identity, expression and timing, the face and hands share a plausible light source with the clothing, and the light does not drift with speech.

### 3. Repair boundaries before adding camera effects

- Inspect the original frame, alpha, recovered foreground color and final composite together. Test against black, white, neutral gray and the target scene. Trace cool edges at the screen-left temple, jaw and sleeve back to source spill, the matte or encoding before changing them.
- Refine uncertain edge pixels locally. Preserve fractional hair coverage, finger gaps, soft fabric and motion blur. Remove original background color from partial pixels before combining in linear light. Compare the current uniform edge smoothing with local treatment. Reject a bright outline, missing hair, a shrinking sleeve or an edge that pulses during motion.
- Compare one measured focus setting with a depth-aware lens blur on the background. Use near and far surfaces and hold depth stable over time. Respect depth discontinuities. Distant objects can legitimately share similar blur. Check the staircase and leaves against a real portrait. Match sharpness, black level, grain and compression once, accounting for noise already in the source. Keep locked pixels protected through the last pre-encode operation.

**Advance when** the normal-size view and native crops both pass, including the fastest gesture. A global blur that hides defects by removing texture fails.

### 4. Prove it in motion

- Use a real locked-camera background take where available. Otherwise retain the [layered approach](README.md) with stationary architecture and subtle independently timed foliage, wind and distant action. Keep motion consistent with the weather. Check for repeated events, reversed movement, timelapse, duplicated people and warped anatomy. Do not chain generated extensions.
- Smooth correction fields and track confidence across frames. Reset at cuts. Check head turns, blinks, hands crossing the badge, speech pauses, occlusions and recovery after missing tracks. Log the largest changes in motion-aligned edge error and illumination and inspect the associated frames.
- Run the available 1,218-frame take, then a genuine uninterrupted 60-second performance with a 60-second plate. At 25 fps that means 1,500 frames. Check the opening, 8–10 seconds, every join, the worst measured frames and the ending. Watch once through at normal speed. A synthetic streaming pass covers plumbing only.

**Advance when** the whole clip passes visual review, no unplanned repeat or drift appears, and the source time range, audio sync, frame count, color and cadence are verified.

### 5. Validate independently and decide whether to ship

- Test open shade, direct sun, sunset, warm interior and a moving outdoor scene. Include held-out speakers, different skin tones, hair, glasses, dark and bright fabric, and movement. Use real on-location controls matched for framing, delivery size and compression. Match translation processing across controls where feasible so mouth artifacts do not reveal the answer.
- Randomize single images and clips with hidden labels. Ask independent viewers whether each looks filmed on location, their confidence and the first cue. Avoid showing the same person in several locations to one viewer. Separately compare the candidate against the best prior version and check fidelity against the translated source.
- Proposed release test for each scene family and for stills and motion separately — the upper 95% confidence bound on the excess share judged composite over real controls should be below 10 percentage points. Set the margin and sample size before the test, include variation across viewers and shots, and report counts and intervals. Inconclusive evidence stays in review. Investigate controls that viewers routinely reject. Any confirmed identity or timing regression blocks promotion.
- Record device, runtime, peak memory and throughput. Follow the [GPU plan](../../docs/gpu/software-plan.md) using portable tensor operations and software decoding and encoding as the reference. Test AMD Instinct, then Intel Crescent Island on actual hardware when available. Keep production defaults unchanged until the corresponding quality and hardware checks pass.

## Deliverables for each round

Save a reproducible scene description, input hashes, settings and code revision, the previous best, the candidate, matched frames, the worst crop or time range, the completed review and the next decision. Keep source media and renders in the local review folder. Commit only reusable code, tests and review notes. Apply the [review form](realism-review.md) even when the new version looks better than the last one.
