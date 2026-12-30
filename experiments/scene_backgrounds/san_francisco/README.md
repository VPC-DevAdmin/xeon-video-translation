# San Francisco still review

[Matched opening frames](../../../artifacts/review/san-francisco-01/compare.png) show Seine F and A above B and C. [Three poses](../../../artifacts/review/san-francisco-01/poses.png) show A, B and C by row at delivery frames 0, 138 and 300. [Sign detail](../../../artifacts/review/san-francisco-01/signs.png) shows the lower sign on the plate and after the lens. These are static scene tests. No Wan jobs or audio.

## Source and placement

Use the [Seine F English benchmark](../benchmark/README.md) from analysis tick 437, 25 Hz analysis and 24 Hz delivery. Use its 60 Hz detail source, cached restoration, face support, tracked badge, matte, profile, camera and grain. Screen placement changes from x=0 to +300 px for the street and +400 px for the bay. Scale stays at 1.0. The three shots sample the same performance, including an open-handed gesture. Remap local flare and wrap samples into the speaker's coordinates, retain the global plate for the environment and omit the Paris lamps. The hill and shoreline use separate approximate defocus maps.

[Built-in image generation prompts](prompts.md) describe the source plates. A and B independently follow the supplied view across Leavenworth. Their cars, lights and fine geometry differ. C is a generated interpretation of the view from Crissy Field. The 1672 × 941 plates feed a 1920 × 1080 render. For both street shots use the returned clean.png plate with the two high-resolution sign inserts already integrated. The unprocessed street images contain placeholder lettering. Recheck sign attachment if reframing the source. Locations are visual approximations.

## Depth and focus trials

In the [depth comparison](../../../artifacts/review/san-francisco-01/depth.png), B and D use the same wide intersection. D adds a steel rail on a low concrete cap. The closer E and F pair moves Parth to +392 px and keeps the near hydrangeas in view. F adds the same rail. Filter the rail with its alpha before laying it over the focused street, then composite the speaker. The railing is a design trial and does not document existing street furniture.

The [focus comparison](../../../artifacts/review/san-francisco-01/focus.png) keeps the original E and F plates on the left and changes only background optics in E2 and F2 on the right. The [first bend crop](../../../artifacts/review/san-francisco-01/bend.png) is at delivery resolution. The old lens applied a pair of box filters to even the nearest road. For E2 and F2, start from linear unfiltered RGB and interpolate five Gaussian levels from 0.52 to 1.69 px. The hand-drawn depth approximation follows the curb, limits blur on the side facades and keeps the elevated bed nearer than the crest. The screen coordinates are specific to this plate.

In the [overlook comparison](../../../artifacts/review/san-francisco-01/overlook.png), G and H use the same bridge plate at +414 px presenter offset. Both include the ship, static headlamp cues and gentle attenuation of skylight on the parapet near the presenter. H places two distant, coat-clad adult visitors on the lower terrace and clips the layer at the near wall. This is a scale and occlusion study. Motion, foot contact, traffic paths, ship speed, wake and water reflections still need testing.

## Overlook dusk lighting

The [empty overlook](../../../artifacts/review/san-francisco-01/lighting-G.png) and [visitors](../../../artifacts/review/san-francisco-01/lighting-H.png) comparisons put the original above the revision. [Three matched poses](../../../artifacts/review/san-francisco-01/lighting-poses.png) show G2 above H2.

Use SF-G as the base. Before adding visitors, blend in neutral.png on the affected water and the dry concrete cap only. Retain the original sky, lamps, ship, framing and placement. The dark pier reflections belong to the water texture. Keep the dry parapet under diffuse sky fill and the existing presenter shading.

For G2 and H2 the renderer places warm glints on bright ripples beneath selected fixed lamps in linear light before defocus. The paths narrow and shorten toward the far bank. Their positions and visibility limits are specific to this view. The returned clean.png excludes both the added glints and the simulated headlamps. These are still studies. For motion, derive the highlights from moving water, track the ship and wake as occluders and keep all added light behind the railing and visitors.

## Real Lombard Street viewpoints

Use [the scene-selection checklist](../presenter-scenes.md#check-the-place-and-the-silhouette-before-animation). Earlier synthetic streets are superseded. The first review is the unmodified street view. Inspect the pavement, landing, traffic, rail and head background together. The original photo shows the view from the photographer's position. A waist-up composite can only suggest the speaker's footing.

| Trial | Original file in the review scout directory | Photographer, original and license |
|---|---|---|
| I · Coit Tower from Lombard | [r13.jpg](../../../artifacts/review/san-francisco-01/scout/r13.jpg) | l0da_ralta, [Coit tower view from Lombard str.](https://commons.wikimedia.org/wiki/File:Coit_tower_view_from_Lombard_str.%2C_San_Francisco%2C_CA%2C_USA_%289482170416%29_%282%29.jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| J · Along the downhill sidewalk | [down.jpg](../../../artifacts/review/san-francisco-01/scout/down.jpg) | Zoran Kurelić Rabko, [Looking down crooked Lombard St from sidewalk](https://commons.wikimedia.org/wiki/File:Looking_down_crooked_Lombard_St_from_sidewalk.jpg), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| K · Looking up the stairs | [steps.jpg](../../../artifacts/review/san-francisco-01/scout/steps.jpg) | Dietmar Rabich / Wikimedia Commons / [San Francisco (CA, USA), Lombard Street -- 2022 -- 3079](https://commons.wikimedia.org/wiki/File:San_Francisco_%28CA%2C_USA%29%2C_Lombard_Street_--_2022_--_3079.jpg) / [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| L · Dusk and switchbacks | [r20.jpg](../../../artifacts/review/san-francisco-01/scout/r20.jpg) | Ana Raquel S. Hernandes, [Crooked section of Lombard Street, San Francisco (December 2011)](https://commons.wikimedia.org/wiki/File:Crooked_section_of_Lombard_Street%2C_San_Francisco_%28December_2011%29%286787701700%29.jpg), [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |

These are private framing studies. Carry the source credits and modification notes with the previews. Review ShareAlike terms and rights in the presenter footage before external use. The photographs predate this project and may differ from current conditions.

For [the contact sheet](../../../artifacts/review/san-francisco-01/lombard-sites.png) and [three poses](../../../artifacts/review/san-francisco-01/lombard-poses.png), the renderer crops to 16:9, reduces plate chroma by one third, interpolates circular defocus diameters of 9, 15, 23 and 31 px in linear light and balances pale neutral fabrics. Only L starts at dusk. L also boosts existing highlights before the lens pass and lowers presenter exposure by about one third of a stop. Keep the crops and depth estimates specific to these photographs. These static previews do not establish traffic motion, usable clearance or the physical distance to a hedge.

The [I and I2 comparison](../../../artifacts/review/san-francisco-01/coit-focus.png) uses the same l0da_ralta photograph. I2 shifts the crop down 110 source pixels to clear the roof from the crown and limits defocus to 15 px so Coit Tower remains legible. The crowd would require genuine moving footage to hold up in video. J has a plausible path but harsh sun in the gardens. K shows the stair alignment best but obscures the curves. L puts a streetlight against the temple and loses the road in the shadows. Keep all four locations at still review.

To reproduce the photographic previews, save each original under the filename above in the scout directory, sync those four JPEGs into the worker directory and add SF-I SF-I2 SF-J SF-K SF-L to the loop below. Restore the source filenames exactly. Run the checks with the same scout directory under the local output directory.

## Other viewpoints to scout

| Candidate | Where to place the camera and presenter | Ordinary movement | Reject if |
|---|---|---|---|
| California Street near Powell | Start from the [eastward view by Sylvain Kalache](https://commons.wikimedia.org/wiki/File:San_Francisco%2C_California_St%2C_looking_east_near_Powell_St_%285698412271%29.jpg). Find a wide corner with room for both positions on the sidewalk. Frame along the curb with a building across the intersection behind the hair. | Headlights down the hill. A cable car only if an actual take supports the full path. | Framing needs a centerline camera, a rail crossing the tracks or a facade within arm’s reach. |
| Tokyo Tower | Scout an actual elevated sidewalk with an unobstructed tower view to the left, offices well behind the right side and a rail with visible ground clearance. | Traffic below, passing behind fixed structures. | The tower and road are visible only from a fictional walkway or lit windows intersect the temples. |
| Chicago River | Scout a riverwalk bend looking past a bridge with a shaded facade on the opposite bank. Keep the near coping parallel to the camera. | Ripples, reflected lights and distant traffic. | A facade becomes a flat wall, or the rail cuts the face and shoulders. |

These are location briefs pending photographic verification. The synthetic street with a wall crossing the rails and the synthetic hedge across Lombard are excluded from the shortlist.

## Reproduction on XE7740

From the repository root with the existing Seine and London source directories in place, use a dedicated worker directory and a free device. Run the following commands once per chosen variant. The scene render uses a temporary encode with a fixed plate to keep the full temporal history and match the benchmark's selected poses. Only stills and audit records are returned.

```bash
src=experiments/scene_backgrounds/san_francisco
work=/data/scene-dec10/scenes/san-francisco-01
out=artifacts/review/san-francisco-01
mkdir -p "$out"
rsync -a "$src/" "$src/../benchmark/SeineF.scene.json" "xe7740:$work/"
for name in SF-A SF-B SF-C SF-D SF-E SF-F SF-E2 SF-F2 SF-G SF-H SF-G2 SF-H2; do
    ssh xe7740 "cd $work && bash run.sh 1 $name"
    rsync -a --include='*.png' --include='audit.json' --exclude='*' "xe7740:$work/$name/" "$out/$name/"
done
bash "$src/check.sh" "$out"
```
