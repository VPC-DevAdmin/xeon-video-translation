# Ten locations with Parth

Open [the comparison viewer](index.html) in the exported folder. Left and right arrows cycle locations. Keys 1–3 change poses. B toggles the Seine F comparison. H enlarges the head. Select any frame to open its full 1920 × 1080 PNG. The clean plate shows the opening composition before grain. All moving elements described below are proposals for a future test.

## How to judge the stills

Look at each frame briefly at normal size before opening the notes. Compare the same gesture in Seine F. Check whether the head appears cut out, whether you can picture a place to stand, and whether you can identify the city without reading the caption. Use the open hands pose to check the outline near the rail. The three samples cannot establish motion quality, traffic continuity, matte stability between frames or human acceptance.

**First choices** — Try Chain Bridge for a river scene and Trafalgar Square for a dry-land scene. Budapest has the clearest combination of architecture behind the hair, visible moving water potential and a strong identity. Reduce the intensity of the right portal before animation. Trafalgar offers a fountain and bus route with a stone rail. Prague is the most direct comparison with the Seine composition. Check the crown and cathedral headroom before committing.

## Location checks and remaining risks

These are newly generated interpretations. Reference photographs informed the scene descriptions. No reference photograph was composited into the frames. Site photos establish broad visual cues and cannot verify the exact camera, the 3 m setback, barrier spacing, traffic routes or that all depicted features coexist in one view. Verify those on location or against a single licensed view before production. Commercial and lighting rights remain unreviewed.

| Scene and visual reference | Framing decision and what still needs checking | Motion trial |
|---|---|---|
| 01 [London, Queen’s Walk](https://commons.wikimedia.org/wiki/File%3ATower_Bridge_%26_The_Queen%27s_Walk.jpg) | Moved Parth right to keep both towers visible. The brick warehouse and its relationship to the upstream viewpoint are uncertain. The river opening is small. | Tiny bridge traffic, launch, ripples. |
| 02 [Prague, Vltava](https://www.horydoly.cz/galerie/157076/fotka/33869?backId=90281) | Centered between river views. The spires are tight against the upper crop and bright sky still meets the crown. Verify weir alignment. | Weir foam, boat and reflected light. No bridge traffic. |
| 03 [Budapest, Duna-korzó](https://hoszamo.hu/duna-korzo-es-szoborseta-budapesten/) | Shifted slightly left to leave both portals visible. Check the castle alignment, which the generated image compresses. | Boat wake, current, distant deck traffic. Omit the quay tram where tracks are hidden. |
| 04 [Porto, Gaia waterfront](https://portonorte.blogspot.com/2011/12/porto-pela-marginal-ribeirinha-de-gaia_21.html) | The arch on the right is recognizable. Move the paired towers away from the crown by adjusting the camera. Verify the specific railed quay segment. | Upper-deck transit, boat, current. Avoid assuming general car access. |
| 05 [Edinburgh, Princes Street](https://www.filmedinburgh.org/Locations/Princes-Street-548/PrincesSt_Mound_Castle1) | Castle left and ridge behind Parth. The sleeves lose separation against the garden. Verify the ridgeline and spire spacing. | Flag and canopy. A third reliable source needs a visible road. |
| 06 [Paris, Concorde](https://www.paris.fr/pages/sept-realisations-emblematiques-de-jacques-ignace-hittorff-l-architecte-de-la-gare-du-nord-22333) and [stone setting](https://commons.wikimedia.org/wiki/File%3AStatue_of_Bordeaux_on_place_de_la_Concorde%2C_Paris_12_October_2012.jpg) | The oblique view preserves the colonnade behind the face. Check the exact location of this balustrade relative to the obelisk and fountain. | Fountain jets, passing vehicles and wet-road reflections. |
| 07 [London, National Gallery view](https://commons.wikimedia.org/wiki/File%3ATrafalgar_Square_panorama.jpg) | Angled toward the west side to protect the head outline. The square is unusually empty and the stone rail falls below the target height. | Fountain, perimeter bus and moving reflections. |
| 08 [Vienna, Albertina](https://www.photohound.co/spot/albertina-1709) | The architecture gives good coverage. The rail obscures much of the road. Check the Opera facade and visible tracks before animating. | Passing lights and windows. A tram needs verified sight lines. |
| 09 [Lisbon, upper terrace](https://www.theemptynestexplorers.com/blog/our-favorite-things-to-do-in-lisbon) | The lattice anchors his arms. The distant castle is easily overlooked and the skyline reaches his crown. | Distant traffic and windows. Cloud area too small for dependable third motion. |
| 10 [Berlin, Platz des 18. März](https://www.ryoko.info/01en/berlin/008berlin.html) | Separate bollards expose a large area of ground. Tree shadows were lifted to meet head brightness. Verify bollard shape, road and gate sight line. | Crossing traffic, damp-road reflections and slight canopy movement. |

## Method and limits

The render uses the hash-checked English Seine F delivery at frames 0, 138 and 300 at 24 fps. The approved subject scale is 1.0. The renderer pairs the output with the existing 25 fps original-take alpha cache using the recorded trim and shared camera transform. It pulls boundary color from neighboring subject pixels, applies fractional edge wrap and composites in approximate linear light. The opaque subject is checked for pixel preservation before writing. This reuse of an already finished foreground can retain minor edge contamination. The final render should return to the original take and include a full moving matte check.

Only horizontal placement changes across scenes. The background optics use a depth approximation based on frame height with Gaussian sigma 3.0, 3.65 and 5.7 px for near, middle and far bands. The grain added to the new plate is 1.32 display levels. The source subject already has grain. These frames show the shared camera position at each sample. Water, vehicles, weather and lights are static.

[Measurements](metrics.json) use Rec. 709 luma weights on display values. Each side samples a 60 px strip starting 5 px beyond the visible head at rows 108–354. The flat-field warning checks 96 × 30 px patches every 5 rows for standard deviation below 4. It misses the top of the head and some diagonal boundaries. Detail is the residual after a 1 px Gaussian, reported globally and as the highest 32 × 32 RMS. Saturation is the 95th percentile of 8-bit HSV S where red is below 1.2 times blue. Sky is the 85th percentile of the top 80 rows, which can include buildings. These are screening measures before added grain. They do not guarantee the thresholds at every pixel or an exact match to the benchmark layers.

## Rebuild in the project

From the project root with FFmpeg, Python, NumPy, OpenCV, Torch and the local project environment available, run `bash experiments/scene_backgrounds/ten_cities/run.sh`. On macOS the Swift helper builds the overview. The input plates are in the same directory as the script. Suffix b identifies the revised backgrounds selected for 01, 03, 05, 06, 07 and 10. Outputs go to `artifacts/review/ten-cities-01`. The ZIP contains the review assets only.
