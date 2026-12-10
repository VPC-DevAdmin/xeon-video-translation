# Run 3: every lead shot from closed-mouth references, faint knowing smirk, eyes locked on the lens; shot 2 is a deliberate slow head turn.
import json, sys
OUT = sys.argv[1]
REFS = ["/work/trailer/refs/closed-1.png", "/work/trailer/refs/closed-2.png", "/work/trailer/refs/closed-5.png"]; CROP = [0, 300, 1080, 1500]
ID = ("The three photos show the same real man from slightly different moments. Make a new photograph of exactly this man: "
      "identical face shape, eyes, nose, mouth, skin texture, wrinkles, stubble beard with grey in it, and the same hair. "
      "Do not beautify, do not make him younger, slimmer or more symmetrical, no retouching; he should look like an ordinary real person photographed on a film set. ")
END = (" His lips are closed and relaxed in a faint, knowing half-smile, one corner of his mouth very slightly raised, no teeth visible, a calm confident expression, eyes open and looking directly into the camera lens. "
       "Natural unflattering realistic skin, sharp focus on his face, cinematic film still, 50mm lens at eye level. Only one person in the foreground. No logos, no text, no lettering, no signs, no emblems.")
BASE = " Static shot filmed from a tripod, fixed camera, the framing does not change, no zoom, no push-in. "
TAIL = (" He keeps the same faint knowing half-smile with relaxed closed lips for the entire shot; he never opens his mouth and does not speak. "
        "His face, beard and hair stay exactly the same throughout. Real-time natural speed, photorealistic live-action film, shallow depth of field.")
HOLD = BASE + "He stands still with his eyes fixed steadily on the camera lens the whole time, never glancing away, with at most one quick natural blink." + TAIL
TURN = BASE + ("He starts by looking into the camera, then slowly and deliberately turns his head about 45 degrees to his left, no further, into a three-quarter view with both eyes still visible, to study something off-screen, his eyes moving together with his head, "
               "like a man calmly checking something out; the turn is smooth, unhurried and purposeful, and he holds the look.") + TAIL
CLOSE = " Tight close-up of his head and shoulders, his face large in the frame, face toward the camera."
XCLOSE = " Extreme close-up portrait: only his head, neck and the tops of his shoulders are in the frame, and his face fills most of the height of the frame."
GL = ("He wears Roman arena armour that covers him completely: a segmented steel and dark leather cuirass over a long-sleeved dark red wool tunic, leather arm guards over the sleeves, dark leather gloves, "
      "and a heavy dark red cloak fastened high at the neck. His arms, hands, chest and shoulders are fully covered by clothing and armour; only his face is bare. Bare-headed. ")
GLC = "He wears dark Roman armour with plain segmented steel shoulder plates over a dark red tunic and a heavy dark red cloak fastened high at the neck, bare-headed. "
WE = "He wears a smooth, plain, long brown leather duster coat with clean straight edges, a dark vest, a red bandana at the neck and brown leather gloves, bare-headed. "
DE = "He wears a 1920s trench coat over a dark suit, white shirt and tie, bare-headed. "
HE = "He wears a plain matte black and gold armoured superhero suit with a teal cape, completely plain chest with no emblem or symbol anywhere, no mask, bare-headed. "
T = {
 "detective": {"cards": ["EVERY SYSTEM HAS ITS SECRETS", "ONE MAN FINDS THE ANSWERS"], "scenery": "v2-detective-scn", "shots": [
   ("r3-detective-1", DE, "He stands in a narrow brick alley at night with his hands in his trench coat pockets, a single lamp above a doorway behind him, mist and wet pavement, a vintage 1920s car parked at the far end of the alley with its headlamps on. Medium shot from the waist up, face toward the camera.",
    "1920s film noir movie trailer shot of the detective standing in the alley with his hands in his coat pockets. Mist drifts through the headlamp beams of the car behind him, rain drips from a fire escape, the lamp above the door flickers, his coat moves slightly in the wind.", HOLD),
   ("r3-detective-2", DE, "He stands in a dim 1920s telephone exchange room in front of a tall wooden switchboard wall covered in rows of small glowing amber indicator lamps and hanging patch cables, a green banker's lamp on a desk beside him, rain on a window." + CLOSE,
    "1920s film noir movie trailer shot of the detective in the telephone exchange. Behind him the rows of small amber lamps on the switchboard blink on and off in changing patterns, the hanging cables sway slightly, rain runs down the window and the desk lamp glows.", TURN),
   ("r3-detective-3", DE, "He stands on a rainy 1920s city street at night with blurred vintage automobiles, their round headlamps and glowing gas street lamps behind him, rain falling." + CLOSE,
    "1920s film noir movie trailer final shot of the detective on the rainy street. Rain falls, blurred vintage cars with round headlamps drive slowly past behind him and their lights slide across the wet street.", HOLD)]},
 "hero": {"cards": ["WHEN THE DATA NEEDS A DEFENDER", "A HERO RISES"], "scenery": "hero-s1", "shots": [
   ("r3-hero-1", HE, "He stands in the middle of a city street at night with blurred emergency vehicle lights and drifting smoke behind him and wet asphalt reflecting the lights, low angle. Medium shot from the waist up, arms relaxed at his sides, face toward the camera.",
    "Movie trailer shot of the hero standing in the street at night, low angle. Smoke drifts past, red and blue emergency lights pulse softly in the blurred background, embers float through the air, his teal cape sways gently.", HOLD),
   ("r3-hero-2", HE, "He stands in the middle of a long aisle of a modern data centre between two rows of tall black server racks, the racks covered in small glowing teal and blue status lights, cool light from above and thin haze in the air." + CLOSE,
    "Movie trailer shot of the hero in the data centre aisle. Behind him the small teal and blue status lights on the server racks blink and ripple in waves down the aisle, thin haze drifts through the cool light, his teal cape moves very slightly.", TURN),
   ("r3-hero-3", HE, "He stands on a rooftop above the city at sunrise with warm golden light rimming his shoulder and blurred towers behind." + CLOSE,
    "Movie trailer final shot of the hero above the city in golden sunrise light. His hair and cape move gently in the wind and the blurred city glitters behind him.", HOLD)]},
 "gladiator": {"cards": ["COMPLEXITY RULED THE ARENA", "UNTIL A CHAMPION STEPPED IN"], "scenery": "gladiator-s1", "shots": [
   ("r3-gladiator-1", GL, "He stands in the centre of an ancient Roman amphitheatre built of weathered stone, with both gloved hands resting on the pommel of a sword whose point is planted in the sand, the stone stands packed with a blurred cheering crowd and red banners behind him, bright daylight. Medium shot from the waist up, face toward the camera.",
    "Movie trailer shot of the gladiator standing in the ancient stone arena with his hands on his planted sword. His red cloak moves gently in the wind, dust blows across the sand, the distant blurred crowd behind him cheers and waves and the red banners ripple.", HOLD),
   ("r3-gladiator-2", GLC, "He is in a dark stone tunnel beneath a Roman arena, warm torchlight on one side of his face and a shaft of daylight behind him." + XCLOSE,
    "Movie trailer shot of the gladiator in the torchlit tunnel. The torch flames flicker, dust floats through the shaft of daylight behind him, his cloak shifts slightly.", TURN),
   ("r3-gladiator-3", GLC, "He is in an ancient stone Roman arena at golden hour, the low sun behind his shoulder making a warm rim of light, blurred empty stone stands behind, nobody else in view." + XCLOSE,
    "Movie trailer final shot of the gladiator in golden light. Dust drifts through the low sunlight behind him and his cloak stirs in the wind.", HOLD)]},
 "western": {"cards": ["THE AI FRONTIER IS WIDE OPEN", "SOMEONE HAS TO TAME IT"], "scenery": "western-s1", "shots": [
   ("r3-western-1", WE, "He stands in open desert at sunset beside a saddled brown horse that stands just behind his shoulder, red mesas on the horizon. Medium shot from the waist up, his coat hanging open, face toward the camera.",
    "Western movie trailer shot of the gunslinger standing in the desert at sunset. His long coat moves gently in the wind, the horse behind him flicks its ears and swishes its tail, dust and dry grass blow past, clouds drift across the red sky.", HOLD),
   ("r3-western-2", WE, "He stands in the dusty main street of an 1880s frontier town with blurred wooden storefronts and a horse tied at a hitching rail behind him, harsh afternoon sun." + CLOSE,
    "Western movie trailer shot of the gunslinger in the dusty street. Dust blows past, his hair and bandana move in the wind, the blurred horse behind him flicks its tail and shifts its weight.", TURN),
   ("r3-western-3", WE, "He stands in the frontier town street at golden hour with the low sun behind his shoulder making a warm rim of light, blurred wooden buildings behind." + CLOSE,
    "Western movie trailer final shot of the gunslinger in golden light. Dust drifts through the sunlight behind him and his hair moves in the wind.", HOLD)]},
}
plan = {}
for g, d in T.items():
    plan[g] = {"cards": d["cards"], "scenery": d["scenery"], "shots": []}
    for name, wear, still, mot, kind in d["shots"]:
        for seed in (1, 2):
            json.dump({"ref": REFS, "crop": CROP, "seed": seed, "prompt": ID + wear + still + END}, open(f"{OUT}/jobs/qie/{name}-c{seed}.json", "w"), indent=1)
        plan[g]["shots"].append({"clip": name, "motion": mot + kind})
json.dump(plan, open(f"{OUT}/plan3.json", "w"), indent=1)
