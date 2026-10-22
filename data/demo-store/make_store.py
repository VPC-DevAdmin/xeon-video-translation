"""Build the simulated home-improvement store the demo assistant knows: a catalog with
prices, stock and shelf locations, and a floor plan the page draws.

    python data/demo-store/make_store.py            # writes catalog.json and layout.json here

The store, SKUs, prices, stock and shelf locations are simulated. Product brands are real
manufacturers, assigned only to product types they make, with generic product names (no
model numbers or specifications are attributed to them); unbranded staples carry the
store's own label. Pass --fictional-brands for invented brand names throughout."""
import sys
import json
import random
from pathlib import Path

STORE = {"id": "hearthstone-demo", "name": "Hearthstone Home Center",
         "hours": "6 AM to 10 PM every day; the garden center closes at 8 PM",
         "services": ["paint color matching at the paint desk (aisle 1)", "key cutting at the hardware desk (aisle 6)",
                      "lumber cutting in the lumber yard (two free cuts per board)", "tool rental next to the contractor entrance",
                      "free curbside pickup for online orders"]}

# Aisle number -> department. The garden center (G1-G4) and lumber yard (L1-L3) sit outside the main floor.
AISLES = {
    "1": "Paint", "2": "Paint Supplies", "3": "Drywall & Patching", "4": "Caulk, Adhesives & Sealants",
    "5": "Fasteners", "6": "Hardware", "7": "Hand Tools", "8": "Power Tools", "9": "Electrical",
    "10": "Lighting", "11": "Plumbing", "12": "Bath", "13": "Kitchen", "14": "Flooring", "15": "Tile",
    "16": "Storage & Organization", "17": "Cleaning", "18": "Safety & Workwear", "19": "Heating & Cooling",
    "20": "Doors & Windows", "21": "Building Materials", "22": "Outdoor Living",
    "G1": "Garden Soil & Mulch", "G2": "Garden Tools", "G3": "Watering", "G4": "Lawn & Pest", "G5": "Outdoor Power Equipment",
    "L1": "Dimensional Lumber", "L2": "Plywood & Sheet Goods", "L3": "Trim & Moulding",
}

# (aisle, brand, name, size/unit, price, description, keywords)
P = []


def add(aisle, brand, name, size, price, description, keywords):
    P.append((aisle, brand, name, size, price, description, keywords))


# ---- Paint (1) and paint supplies (2)
for line, price, note in (("Everyday", 27.98, "good coverage for low-traffic rooms"),
                          ("Signature", 38.98, "paint and primer in one, scrubbable"),
                          ("Ultra", 49.98, "one-coat hide, stain resistant, most durable")):
    for finish in ("Flat", "Eggshell", "Satin", "Semi-Gloss"):
        add("1", "ProCoat", f"{line} Interior Paint, {finish}", "1 gal", price,
            f"{note}; {finish.lower()} finish", ["paint", "interior", "wall paint", finish.lower(), line.lower()])
add("1", "ProCoat", "Mildew-Resistant Interior Paint, Satin", "1 gal", 44.98,
    "mildew-resistant finish for bathrooms and kitchens, handles humidity and scrubbing",
    ["paint", "bathroom", "kitchen", "mildew", "moisture", "humidity", "satin"])
add("1", "ProCoat", "Exterior Paint & Primer, Satin", "1 gal", 52.98, "weather and fade resistant for siding and trim",
    ["paint", "exterior", "siding", "outdoor"])
add("1", "ProCoat", "Ceiling Paint, Flat White", "1 gal", 29.98, "spatter-resistant flat white for ceilings", ["paint", "ceiling"])
add("1", "ProCoat", "Cabinet & Trim Enamel, Semi-Gloss", "1 qt", 26.98, "self-leveling enamel for cabinets, doors and trim",
    ["paint", "cabinet", "trim", "enamel", "doors"])
add("1", "SealGuard", "Stain-Blocking Primer", "1 gal", 32.98, "blocks water stains, smoke and tannin bleed; seals new drywall",
    ["primer", "stain blocking", "water stain", "smoke", "drywall"])
add("1", "SealGuard", "Mildew-Resistant Bath Primer", "1 qt", 17.98, "primer for bathrooms and other humid rooms; resists mildew",
    ["primer", "bathroom", "mildew", "moisture", "humidity"])
add("1", "SealGuard", "Bonding Primer", "1 qt", 19.98, "grips glossy surfaces like tile, laminate and old oil paint",
    ["primer", "bonding", "glossy", "laminate", "tile", "cabinets"])
add("1", "SealGuard", "Drywall Primer-Sealer", "1 gal", 18.98, "low-cost sealer for new drywall and patches before painting",
    ["primer", "drywall", "patch", "sealer", "new drywall"])
add("1", "SealGuard", "Shellac Primer Spray", "13 oz", 12.98, "spray primer for spot-sealing patches, knots and stains",
    ["primer", "spray", "shellac", "spot prime", "patch", "knots"])
for size, price in (("2 in", 9.97), ("2.5 in", 12.97), ("3 in", 14.97)):
    add("2", "TrueStroke", f"Nylon-Polyester Angled Sash Brush", size, price,
        "all-paint brush for latex and oil; angled tip for cutting in along trim",
        ["brush", "paint brush", "angled", "cutting in", "latex", "trim", "sash"])
add("2", "TrueStroke", "Flat Wall Brush", "4 in", 16.97, "wide brush for large flat areas", ["brush", "paint brush", "wall"])
for nap, use in (("3/8 in", "smooth to semi-smooth walls and ceilings"), ("1/2 in", "lightly textured walls"),
                 ("3/4 in", "rough surfaces like stucco and masonry")):
    add("2", "TrueStroke", f"Microfiber Roller Cover, {nap} nap", "9 in, 3-pack", 13.97, f"for {use}",
        ["roller", "roller cover", "nap", "microfiber"])
add("2", "TrueStroke", "Roller Frame", "9 in", 6.97, "heavy-duty frame with threaded handle for extension poles", ["roller", "roller frame"])
add("2", "TrueStroke", "Extension Pole", "4-8 ft", 19.97, "telescoping pole for ceilings and high walls", ["extension pole", "ceiling", "roller"])
add("2", "TrueStroke", "Paint Tray Kit", "9 in, 7-piece", 11.97, "tray, liners, frame, cover and brush", ["paint tray", "kit", "roller"])
add("2", "EdgeLine", "Painter's Tape, Delicate Surfaces", "1.41 in x 60 yd", 7.48, "clean release on fresh paint and wallpaper",
    ["painter's tape", "tape", "masking", "trim"])
add("2", "EdgeLine", "Painter's Tape, Multi-Surface", "1.88 in x 60 yd", 8.98, "sharp lines on trim, glass and walls; 14-day clean removal",
    ["painter's tape", "tape", "masking", "trim"])
add("2", "Hearth Basics", "Canvas Drop Cloth", "9 x 12 ft", 19.98, "reusable absorbent canvas; won't slip on floors", ["drop cloth", "canvas", "protect floors"])
add("2", "Hearth Basics", "Plastic Drop Cloth", "9 x 12 ft, 2 mil", 3.98, "disposable plastic sheeting for furniture", ["drop cloth", "plastic", "sheeting"])
add("2", "Hearth Basics", "Paint Stir Sticks", "10-pack", 1.98, "wooden mixing sticks", ["stir stick", "mixing"])
add("2", "Hearth Basics", "TSP Substitute Cleaner", "32 oz", 8.48, "degreases and dulls walls before painting", ["cleaner", "tsp", "degreaser", "prep", "wash walls"])

# ---- Drywall & patching (3)
add("3", "WallMend", "Lightweight Spackling", "8 oz", 6.98, "fills nail holes and small dents; no shrinking, sand in 30 minutes",
    ["spackle", "spackling", "nail holes", "small holes", "dents", "patch"])
add("3", "WallMend", "All-Purpose Joint Compound, Premixed", "4.5 gal", 18.98, "for taping, finishing and skim coats",
    ["joint compound", "mud", "taping", "skim coat", "drywall"])
add("3", "WallMend", "Lightweight Joint Compound, Premixed", "1 gal", 12.48, "easy sanding topping compound for patches",
    ["joint compound", "mud", "lightweight", "patch", "drywall"])
add("3", "WallMend", "Setting-Type Joint Compound, 20-minute", "18 lb bag", 15.98, "hardens fast with low shrinkage for deep fills",
    ["joint compound", "setting type", "hot mud", "deep holes", "quick set"])
add("3", "WallMend", "Self-Adhesive Wall Patch", "6 x 6 in", 6.48, "aluminum mesh patch for holes up to 5 inches",
    ["drywall patch", "patch", "hole", "mesh", "doorknob hole"])
add("3", "WallMend", "Drywall Repair Kit", "kit", 12.98, "patch, spackle, putty knife and sanding pad for holes up to 4 inches",
    ["drywall repair", "patch kit", "hole", "kit"])
add("3", "WallMend", "Fiberglass Mesh Drywall Tape", "1.88 in x 300 ft", 7.98, "self-adhesive joint tape", ["drywall tape", "mesh tape", "joints", "cracks"])
add("3", "WallMend", "Paper Drywall Tape", "2.06 in x 250 ft", 4.48, "strong paper tape for joints and inside corners", ["drywall tape", "paper tape", "corners"])
add("3", "Forge", "Flexible Putty Knife", "2 in", 5.97, "for spackling small holes", ["putty knife", "spackle", "patch"])
add("3", "Forge", "Taping Knife", "6 in", 9.97, "stainless blade for joint compound", ["taping knife", "drywall knife", "mud"])
add("3", "Forge", "Drywall Sanding Sponge, Medium/Fine", "2-pack", 4.97, "dual-grit sponge for patches", ["sanding sponge", "sanding", "patch"])
add("3", "Hearth Basics", "Drywall Panel, 1/2 in", "4 x 8 ft", 15.48, "standard wall panel", ["drywall", "sheetrock", "panel", "wallboard"])
add("3", "Hearth Basics", "Moisture-Resistant Drywall, 1/2 in", "4 x 8 ft", 19.98, "for bathrooms and laundry rooms", ["drywall", "moisture resistant", "bathroom", "green board"])

# ---- Caulk, adhesives & sealants (4)
add("4", "SealRight", "Kitchen & Bath Silicone Sealant, White", "10.1 oz", 9.98, "100% silicone, mold and mildew resistant, waterproof",
    ["caulk", "silicone", "bathroom", "tub", "shower", "sink", "mildew", "waterproof"])
add("4", "SealRight", "Painter's Acrylic Latex Caulk", "10.1 oz", 3.98, "paintable caulk for trim gaps and baseboards",
    ["caulk", "paintable", "trim", "baseboard", "gaps"])
add("4", "SealRight", "Window & Door Sealant, Clear", "10.1 oz", 8.48, "exterior-grade, flexible, paintable", ["caulk", "window", "door", "exterior", "drafts"])
add("4", "SealRight", "Caulk Gun, Smooth Rod", "standard", 7.98, "dripless caulk gun", ["caulk gun", "caulk"])
add("4", "SealRight", "Caulk Removal Tool", "3-in-1", 5.98, "removes old caulk and smooths new beads", ["caulk removal", "caulk tool", "smoothing"])
add("4", "SealRight", "Construction Adhesive, Heavy Duty", "10 oz", 5.48, "bonds wood, drywall, concrete and foam", ["construction adhesive", "glue", "adhesive"])
add("4", "SealRight", "Wood Glue", "8 oz", 4.98, "strong interior wood glue, sandable", ["wood glue", "glue", "woodworking"])
add("4", "SealRight", "Expanding Foam Sealant", "12 oz", 6.98, "fills gaps up to 1 inch around pipes and windows", ["spray foam", "foam", "gaps", "insulation", "drafts"])
add("4", "SealRight", "Two-Part Epoxy, 5-minute", "0.85 oz", 6.48, "bonds metal, ceramic, glass and wood", ["epoxy", "glue", "repair"])

# ---- Fasteners (5) and hardware (6)
for kind, price in (("1-1/4 in drywall screws", 7.98), ("1-5/8 in drywall screws", 8.98), ("2-1/2 in wood screws", 10.98),
                    ("3 in deck screws, exterior", 32.98)):
    add("5", "IronGrip", kind.capitalize(), "1 lb box" if "deck" not in kind else "5 lb box", price,
        "coated, sharp point, star drive", ["screws", kind.split(" ")[1], "fasteners"] + (["deck"] if "deck" in kind else []))
add("5", "IronGrip", "Self-Drilling Drywall Anchors with Screws", "25-pack", 8.98, "holds up to 50 lb in 1/2 in drywall",
    ["anchors", "drywall anchors", "wall anchor", "hang", "picture", "shelf"])
add("5", "IronGrip", "Toggle Bolts, Heavy Duty", "10-pack", 11.98, "holds up to 100 lb in drywall", ["toggle bolt", "anchors", "heavy", "tv mount", "shelf"])
add("5", "IronGrip", "Picture Hanging Kit", "100-piece", 9.98, "hooks, nails and wire for frames and mirrors", ["picture hanging", "hooks", "frames", "mirror"])
add("5", "IronGrip", "Finish Nails, 2 in", "1 lb", 5.98, "for trim and moulding", ["nails", "finish nails", "trim"])
add("5", "IronGrip", "Concrete Screws, 1/4 x 2-3/4 in", "25-pack", 12.98, "drive into concrete and brick with a masonry bit", ["concrete screws", "masonry", "brick"])
add("6", "Keystone", "Door Hinge, Satin Nickel", "3.5 in, 3-pack", 9.98, "residential interior door hinges", ["hinge", "door", "hardware"])
add("6", "Keystone", "Passage Door Knob, Satin Nickel", "each", 14.98, "non-locking knob for halls and closets", ["door knob", "doorknob", "passage", "hardware"])
add("6", "Keystone", "Privacy Lever, Matte Black", "each", 22.98, "locking lever for bedrooms and bathrooms", ["door lever", "privacy", "lock", "bathroom"])
add("6", "Keystone", "Single-Cylinder Deadbolt", "each", 29.98, "Grade 2 security deadbolt", ["deadbolt", "lock", "security", "front door"])
add("6", "Keystone", "Cabinet Pulls, Brushed Brass", "3 in, 10-pack", 24.98, "kitchen cabinet hardware", ["cabinet pulls", "handles", "kitchen", "cabinet hardware"])
add("6", "Keystone", "Magnetic Door Stop", "each", 6.98, "wall mount, holds door open", ["door stop", "doorstop"])

# ---- Hand tools (7) and power tools (8)
for name, size, price, desc, kw in (
        ("Claw Hammer", "16 oz", 17.97, "fiberglass handle, anti-vibration grip", ["hammer"]),
        ("Tape Measure", "25 ft", 14.97, "magnetic hook, 11 ft standout", ["tape measure", "measuring"]),
        ("Torpedo Level", "9 in", 9.97, "magnetic, three vials", ["level"]),
        ("Box Level", "48 in", 29.97, "aluminum, for shelves and framing", ["level"]),
        ("Utility Knife", "retractable", 8.97, "quick blade change, includes 5 blades", ["utility knife", "box cutter", "knife"]),
        ("Screwdriver Set", "10-piece", 19.97, "Phillips and slotted, cushion grip", ["screwdriver", "set"]),
        ("Adjustable Wrench", "10 in", 15.97, "wide jaw opening", ["wrench", "adjustable wrench"]),
        ("Tongue-and-Groove Pliers", "10 in", 16.97, "for plumbing nuts and fittings", ["pliers", "plumbing", "channel locks"]),
        ("Stud Finder", "electronic", 24.97, "finds wood and metal studs and live AC wire", ["stud finder", "studs", "hang", "tv"]),
        ("Hacksaw", "12 in", 12.97, "cuts metal, PVC and plastic pipe", ["hacksaw", "saw", "pipe"]),
        ("Pry Bar", "15 in", 11.97, "for trim and molding removal", ["pry bar", "crowbar", "demolition", "trim removal"])):
    add("7", "Forge", name, size, price, desc, kw)
for name, size, price, desc, kw in (
        ("20V Cordless Drill/Driver Kit", "1/2 in", 99.00, "two batteries, charger, bag; drives screws and drills holes", ["drill", "cordless drill", "driver", "20v"]),
        ("20V Impact Driver", "tool only", 89.00, "high torque for long screws and lag bolts", ["impact driver", "20v", "deck screws"]),
        ("20V Circular Saw", "6-1/2 in, tool only", 109.00, "cuts lumber and plywood", ["circular saw", "saw", "20v", "plywood", "lumber"]),
        ("20V Jigsaw", "tool only", 79.00, "curved cuts in wood and countertops", ["jigsaw", "saw", "curves"]),
        ("Random Orbit Sander", "5 in, corded", 59.00, "smooth finish on wood and patches", ["sander", "orbital sander", "sanding"]),
        ("20V Oscillating Multi-Tool", "tool only", 99.00, "cuts trim, grout and drywall in tight spots", ["multi-tool", "oscillating", "grout removal", "trim"]),
        ("Drill Bit Set", "29-piece", 34.97, "titanium bits for wood, metal and plastic", ["drill bits", "bits"]),
        ("Masonry Drill Bit Set", "5-piece", 14.97, "carbide tips for brick and concrete", ["masonry bits", "concrete", "brick", "drill bits"]),
        ("Spade Bit Set", "6-piece", 12.97, "fast holes in wood up to 1 inch", ["spade bits", "drill bits", "wood"])):
    add("8", "VoltEdge" if "Set" not in name else "Forge", name, size, price, desc, kw)

# ---- Electrical (9) and lighting (10)
for name, size, price, desc, kw in (
        ("Tamper-Resistant Outlet, White", "15 A, 10-pack", 9.98, "standard duplex receptacles", ["outlet", "receptacle", "electrical"]),
        ("GFCI Outlet, White", "15 A", 19.98, "required near water in kitchens, baths and outdoors", ["gfci", "outlet", "bathroom", "kitchen", "electrical"]),
        ("USB-C Outlet", "15 A", 27.98, "two USB-C charging ports plus two outlets", ["usb outlet", "outlet", "charging"]),
        ("Single-Pole Light Switch, White", "15 A", 2.98, "standard toggle switch", ["light switch", "switch"]),
        ("LED Dimmer Switch", "single-pole/3-way", 24.98, "flicker-free dimming for LED bulbs", ["dimmer", "switch", "led"]),
        ("Smart Wi-Fi Switch", "single-pole", 34.98, "app and voice control, needs neutral wire", ["smart switch", "wifi", "switch"]),
        ("Non-Contact Voltage Tester", "each", 19.98, "checks for live wires before you work", ["voltage tester", "tester", "safety", "electrical"]),
        ("Wire Nuts Assortment", "100-pack", 6.98, "connectors for 22-10 AWG wire", ["wire nuts", "connectors", "wiring"]),
        ("NM-B Electrical Wire 14/2", "50 ft", 54.98, "for 15 A lighting and outlet circuits", ["wire", "romex", "electrical"]),
        ("Outdoor Extension Cord", "50 ft, 14 gauge", 39.98, "weather-resistant, lighted end", ["extension cord", "outdoor", "cord"]),
        ("Wall Plates, White", "10-pack", 7.98, "for outlets and switches", ["wall plate", "cover plate", "outlet cover"])):
    add("9", "BrightLine", name, size, price, desc, kw)
for name, size, price, desc, kw in (
        ("LED A19 Bulbs, Soft White", "60 W equivalent, 8-pack", 12.98, "2700 K warm light", ["light bulbs", "led", "bulbs", "soft white"]),
        ("LED A19 Bulbs, Daylight", "60 W equivalent, 8-pack", 12.98, "5000 K bright white for garages and kitchens", ["light bulbs", "led", "daylight", "bulbs"]),
        ("LED Flush-Mount Ceiling Light", "13 in", 39.98, "dimmable, easy replacement for old fixtures", ["ceiling light", "light fixture", "flush mount", "led"]),
        ("LED Under-Cabinet Light Kit", "3-bar", 44.98, "plug-in kitchen task lighting", ["under cabinet", "kitchen lighting", "led"]),
        ("Bathroom Vanity Light, 3-Light", "24 in, matte black", 79.98, "over-mirror fixture", ["vanity light", "bathroom", "light fixture"]),
        ("Motion-Sensor Security Light", "LED, dual head", 49.98, "outdoor, dusk to dawn", ["security light", "motion", "outdoor lighting", "flood light"])):
    add("10", "BrightLine", name, size, price, desc, kw)

# ---- Plumbing (11), bath (12), kitchen (13)
for name, size, price, desc, kw in (
        ("Universal Toilet Flapper", "2 in", 7.98, "stops a running toilet; fits most tanks", ["toilet", "flapper", "running toilet", "toilet repair"]),
        ("Toilet Fill Valve", "universal", 12.98, "fixes slow filling or hissing tanks", ["toilet", "fill valve", "toilet repair"]),
        ("Wax Ring with Sleeve", "each", 6.98, "seals a toilet to the floor flange", ["toilet", "wax ring", "toilet install"]),
        ("Toilet Plunger, Flange", "each", 9.98, "for toilet clogs", ["plunger", "clog", "toilet"]),
        ("Drain Snake", "25 ft", 24.98, "clears sink and tub clogs", ["drain snake", "auger", "clog", "drain"]),
        ("Drain Cleaning Strip", "20 in", 4.98, "pulls hair from sink and tub drains", ["drain", "hair clog", "zip it"]),
        ("PTFE Thread Seal Tape", "1/2 in x 520 in", 1.98, "seals threaded pipe joints", ["teflon tape", "thread tape", "plumber's tape", "leak"]),
        ("Push-to-Connect Coupling", "1/2 in", 9.98, "joins copper, PEX and CPVC without tools", ["push fitting", "coupling", "pipe repair", "leak"]),
        ("PEX Tubing, Red", "1/2 in x 100 ft", 39.98, "flexible hot water supply line", ["pex", "pipe", "water line"]),
        ("Braided Faucet Supply Line", "3/8 x 20 in", 7.98, "stainless steel, connects faucet to shut-off", ["supply line", "faucet", "leak"]),
        ("Quarter-Turn Shut-Off Valve", "1/2 x 3/8 in", 11.98, "under-sink stop valve", ["shut off valve", "valve", "sink"]),
        ("Plumber's Putty", "14 oz", 4.48, "seals sink drains and strainers", ["plumber's putty", "sink", "drain"])):
    add("11", "FlowPro", name, size, price, desc, kw)
for name, size, price, desc, kw in (
        ("Single-Handle Bathroom Faucet, Brushed Nickel", "4 in centerset", 69.00, "includes drain assembly", ["bathroom faucet", "faucet", "sink"]),
        ("Rain Showerhead", "8 in, chrome", 39.98, "full-coverage spray", ["showerhead", "shower"]),
        ("Handheld Shower Combo", "5-setting", 49.98, "fixed head plus handheld wand", ["showerhead", "handheld shower", "shower"]),
        ("Bathroom Exhaust Fan", "80 CFM, quiet", 89.00, "removes humidity to prevent mildew; 1.0 sone", ["exhaust fan", "bathroom fan", "ventilation", "mildew", "humidity"]),
        ("Elongated Toilet Seat, Slow-Close", "white", 34.98, "no-slam hinges, easy clean", ["toilet seat"]),
        ("Grab Bar", "24 in, stainless", 29.98, "mounts into studs for safety", ["grab bar", "safety", "bathroom", "shower"])):
    add("12", "FlowPro", name, size, price, desc, kw)
for name, size, price, desc, kw in (
        ("Pull-Down Kitchen Faucet, Stainless", "single handle", 129.00, "magnetic docking spray head", ["kitchen faucet", "faucet", "sink"]),
        ("Garbage Disposal", "1/2 HP", 99.00, "continuous feed, includes mounting", ["garbage disposal", "disposal", "sink"]),
        ("Peel-and-Stick Backsplash Tile", "10 x 10 in, 4-pack", 24.98, "subway look, no grout needed", ["backsplash", "peel and stick", "kitchen", "tile"]),
        ("Cabinet Shelf Liner", "20 in x 6 ft", 9.98, "non-adhesive grip liner", ["shelf liner", "cabinet", "drawer"])):
    add("13", "Hearth Basics" if "Liner" in name or "Backsplash" in name else "FlowPro", name, size, price, desc, kw)

# ---- Flooring (14) and tile (15)
for name, size, price, desc, kw in (
        ("Waterproof Luxury Vinyl Plank, Oak", "20 sq ft/case", 59.80, "click-lock, 100% waterproof, kitchens and baths", ["vinyl plank", "lvp", "flooring", "waterproof"]),
        ("Laminate Flooring, Hickory", "22 sq ft/case", 43.78, "scratch resistant, click-lock", ["laminate", "flooring"]),
        ("Foam Underlayment", "100 sq ft", 24.98, "sound reduction under laminate", ["underlayment", "flooring"]),
        ("Flooring Installation Kit", "3-piece", 19.98, "tapping block, pull bar, spacers", ["flooring tools", "install kit"]),
        ("Quarter-Round Moulding", "8 ft", 6.98, "finishes the gap at baseboards", ["quarter round", "moulding", "trim", "flooring"])):
    add("14", "TerraFloor", name, size, price, desc, kw)
for name, size, price, desc, kw in (
        ("Porcelain Floor Tile, Gray", "12 x 24 in, 15.5 sq ft/case", 31.00, "matte, rated for floors and showers", ["tile", "porcelain", "floor tile"]),
        ("Ceramic Subway Tile, White", "3 x 6 in, 12.5 sq ft/case", 18.75, "glossy wall tile for backsplashes and showers", ["subway tile", "tile", "backsplash", "shower"]),
        ("Pre-Mixed Grout, Bright White", "1 gal", 49.98, "stain resistant, no sealing needed", ["grout", "tile"]),
        ("Grout Sealer", "16 oz", 12.98, "protects cement grout from stains and mildew", ["grout sealer", "sealer", "grout", "mildew", "shower"]),
        ("Grout Removal Tool", "carbide", 7.98, "scrapes out old grout for regrouting", ["grout removal", "grout", "regrout"]),
        ("Thinset Mortar, Modified", "50 lb", 22.98, "for floor and wall tile", ["thinset", "mortar", "tile"]),
        ("Tile Spacers", "1/8 in, 250-pack", 3.98, "even grout lines", ["tile spacers", "tile"]),
        ("Notched Trowel", "1/4 x 3/8 in", 9.98, "spreads thinset for large tile", ["trowel", "tile", "thinset"])):
    add("15", "TerraFloor", name, size, price, desc, kw)

# ---- Storage (16), cleaning (17), safety (18), heating & cooling (19), doors & windows (20)
for aisle, brand, name, size, price, desc, kw in (
        ("16", "Hearth Basics", "Heavy-Duty Storage Tote", "27 gal", 12.98, "stackable with snap lid", ["storage", "tote", "bin"]),
        ("16", "Hearth Basics", "5-Shelf Steel Shelving Unit", "48 x 24 x 72 in", 89.00, "holds 800 lb per shelf", ["shelving", "garage storage", "shelves"]),
        ("16", "Hearth Basics", "Floating Shelf, Walnut", "24 in", 24.98, "hidden bracket, holds 30 lb", ["floating shelf", "shelf", "wall shelf"]),
        ("16", "Hearth Basics", "Garage Wall Hooks", "6-pack", 19.98, "for bikes, ladders and tools", ["hooks", "garage", "storage"]),
        ("17", "Hearth Basics", "Mold & Mildew Remover Spray", "32 oz", 6.98, "bleach-based, kills mold and mildew stains", ["mildew", "mold", "cleaner", "bathroom", "shower"]),
        ("17", "Hearth Basics", "Shop Vacuum", "6 gal, wet/dry", 69.00, "for job site dust and spills", ["shop vac", "vacuum", "wet dry"]),
        ("17", "Hearth Basics", "Microfiber Cleaning Cloths", "24-pack", 14.98, "lint-free", ["cloths", "rags", "microfiber"]),
        ("18", "Hearth Basics", "Safety Glasses", "anti-fog", 6.98, "impact rated", ["safety glasses", "eye protection", "goggles"]),
        ("18", "Hearth Basics", "N95 Dust Masks", "10-pack", 17.98, "for sanding and drywall dust", ["dust mask", "n95", "respirator", "sanding"]),
        ("18", "Hearth Basics", "Nitrile Work Gloves", "3-pair", 9.98, "grip coated, touchscreen tips", ["gloves", "work gloves"]),
        ("18", "Hearth Basics", "Step Ladder, Fiberglass", "6 ft", 89.00, "300 lb rating, non-conductive", ["ladder", "step ladder"]),
        ("18", "Hearth Basics", "Step Stool", "2-step", 29.98, "folding, 225 lb rating", ["step stool", "ladder"]),
        ("19", "AirComfort", "Pleated Air Filter, MERV 11", "16 x 25 x 1 in, 4-pack", 39.98, "captures pollen, pet dander and dust", ["air filter", "hvac", "furnace filter", "merv"]),
        ("19", "AirComfort", "Smart Thermostat", "Wi-Fi", 129.00, "learning schedule and app control; needs C-wire", ["thermostat", "smart thermostat", "hvac"]),
        ("19", "AirComfort", "Programmable Thermostat", "7-day", 39.98, "basic schedule control", ["thermostat"]),
        ("19", "AirComfort", "Ceramic Space Heater", "1500 W", 39.98, "tip-over shutoff", ["space heater", "heater"]),
        ("20", "SealRight", "Foam Weatherstrip Tape", "3/8 in x 17 ft", 6.98, "seals gaps around doors and windows", ["weatherstripping", "drafts", "door", "window", "insulation"]),
        ("20", "SealRight", "Door Sweep, Aluminum", "36 in", 12.98, "blocks drafts under exterior doors", ["door sweep", "drafts", "weatherstripping"]),
        ("20", "SealRight", "Window Insulation Kit", "5-window", 14.98, "shrink film for winter drafts", ["window insulation", "drafts", "window film"]),
        ("20", "Keystone", "Interior Pre-Hung Door, Shaker", "32 in", 149.00, "primed, ready to paint", ["door", "interior door", "pre-hung"])):
    add(aisle, brand, name, size, price, desc, kw)

# ---- Building materials (21), outdoor living (22), garden (G1-G4), lumber (L1-L3)
for aisle, brand, name, size, price, desc, kw in (
        ("21", "StoneSet", "Fast-Setting Concrete Mix", "50 lb", 7.48, "sets fence posts in 20-40 minutes without mixing", ["concrete", "fence post", "quikrete"]),
        ("21", "StoneSet", "Concrete Crack Filler", "10 oz", 7.98, "self-leveling for driveway cracks", ["concrete", "crack", "driveway"]),
        ("21", "StoneSet", "Mortar Mix", "60 lb", 8.98, "for brick, block and stone", ["mortar", "brick", "masonry"]),
        ("21", "Hearth Basics", "Fiberglass Insulation, R-13", "15 in x 32 ft roll", 21.98, "for 2x4 walls", ["insulation", "r-13", "walls"]),
        ("22", "Hearth Basics", "Deck Stain & Sealer, Semi-Transparent", "1 gal", 39.98, "protects decks and fences from sun and water", ["deck stain", "stain", "deck", "fence", "sealer"]),
        ("22", "Hearth Basics", "Deck Cleaner", "1 gal", 14.98, "prepares wood before staining", ["deck cleaner", "deck", "prep"]),
        ("22", "Hearth Basics", "Patio Paver, Gray", "12 x 12 in", 3.48, "concrete paver for patios and walkways", ["pavers", "patio", "walkway"]),
        ("G1", "GreenThumb", "Premium Potting Mix", "1.5 cu ft", 9.97, "for containers, feeds up to 6 months", ["potting soil", "soil", "containers"]),
        ("G1", "GreenThumb", "Raised Bed Soil", "1.5 cu ft", 11.97, "blend for vegetable gardens", ["soil", "raised bed", "vegetables"]),
        ("G1", "GreenThumb", "Brown Hardwood Mulch", "2 cu ft", 3.97, "retains moisture, suppresses weeds", ["mulch", "landscaping"]),
        ("G1", "GreenThumb", "Landscape Fabric", "3 x 50 ft", 14.97, "blocks weeds under mulch", ["landscape fabric", "weed barrier"]),
        ("G2", "GreenThumb", "Bypass Pruning Shears", "8 in", 14.97, "clean cuts on live stems", ["pruners", "shears", "pruning"]),
        ("G2", "GreenThumb", "Round-Point Shovel", "fiberglass handle", 29.97, "for digging and planting", ["shovel", "digging"]),
        ("G2", "GreenThumb", "Leaf Rake", "24 in", 19.97, "clog-free tines", ["rake", "leaves"]),
        ("G2", "GreenThumb", "Wheelbarrow", "6 cu ft", 89.00, "steel tray, flat-free tire", ["wheelbarrow"]),
        ("G3", "GreenThumb", "Flexible Garden Hose", "5/8 in x 50 ft", 29.97, "kink-resistant, lightweight", ["hose", "garden hose"]),
        ("G3", "GreenThumb", "Hose Nozzle, 8-Pattern", "metal", 12.97, "thumb control", ["nozzle", "hose"]),
        ("G3", "GreenThumb", "Oscillating Sprinkler", "3,600 sq ft", 24.97, "adjustable coverage", ["sprinkler", "lawn", "watering"]),
        ("G3", "GreenThumb", "Drip Irrigation Kit", "garden bed", 34.97, "waters beds and containers efficiently", ["drip irrigation", "watering"]),
        ("G4", "GreenThumb", "All-Purpose Lawn Fertilizer", "5,000 sq ft", 29.97, "feeds for up to 3 months", ["fertilizer", "lawn", "grass"]),
        ("G4", "GreenThumb", "Grass Seed, Sun & Shade Mix", "7 lb", 39.97, "covers up to 2,800 sq ft", ["grass seed", "lawn", "bare spots"]),
        ("G4", "GreenThumb", "Weed & Grass Killer", "1.33 gal, ready-to-use", 19.97, "visible results in 3 hours", ["weed killer", "weeds"]),
        ("G4", "GreenThumb", "Ant & Roach Killer", "17.5 oz", 7.97, "indoor and outdoor spray", ["insect killer", "ants", "roaches", "pest"]),
        ("L1", "Hearth Basics", "2 x 4 Stud", "8 ft", 3.98, "kiln-dried framing lumber", ["2x4", "stud", "lumber", "framing"]),
        ("L1", "Hearth Basics", "Pressure-Treated 2 x 6", "8 ft", 9.48, "for decks and outdoor projects", ["pressure treated", "2x6", "lumber", "deck"]),
        ("L1", "Hearth Basics", "Pressure-Treated 4 x 4 Post", "8 ft", 12.98, "fence and deck posts", ["4x4", "post", "pressure treated", "fence"]),
        ("L2", "Hearth Basics", "Sanded Plywood, 3/4 in", "4 x 8 ft", 64.98, "smooth birch face for shelves and cabinets", ["plywood", "sheet goods"]),
        ("L2", "Hearth Basics", "OSB Sheathing, 7/16 in", "4 x 8 ft", 17.98, "subfloors, walls and roof sheathing", ["osb", "sheathing", "sheet goods"]),
        ("L3", "Hearth Basics", "Primed MDF Baseboard", "3-1/4 in x 8 ft", 9.98, "ready to paint", ["baseboard", "trim", "moulding"]),
        ("L3", "Hearth Basics", "Primed Door Casing", "2-1/4 in x 7 ft", 7.98, "colonial profile", ["casing", "door trim", "moulding"]),
        ("L3", "Hearth Basics", "Crown Moulding, Primed", "3-5/8 in x 8 ft", 16.98, "MDF, paint grade", ["crown moulding", "trim", "ceiling"])):
    add(aisle, brand, name, size, price, desc, kw)
for name, size, price, desc, kw in (
        ("Gas Push Mower", "21 in", 329.00, "side discharge and mulching; for small and medium lawns", ["lawn mower", "mower", "push mower", "gas mower"]),
        ("Gas Self-Propelled Mower", "22 in", 449.00, "rear-wheel drive for hills; bag, mulch or discharge", ["lawn mower", "mower", "self-propelled", "gas mower"]),
        ("56V Cordless Mower Kit", "21 in", 549.00, "battery and charger included; quiet, no gas", ["lawn mower", "mower", "battery mower", "cordless", "electric mower"]),
        ("56V String Trimmer Kit", "15 in", 229.00, "battery and charger included", ["string trimmer", "weed eater", "trimmer", "edging"]),
        ("56V Leaf Blower Kit", "battery and charger", 249.00, "for leaves and clippings", ["leaf blower", "blower", "leaves"]),
        ("Hedge Trimmer, Corded", "22 in", 69.00, "dual-action blade", ["hedge trimmer", "hedges", "shrubs"]),
        ("Mower Blade Sharpener", "drill attachment", 14.97, "keeps blades cutting clean", ["mower blade", "sharpener"])):
    add("G5", "GreenThumb", name, size, price, desc, kw)


# Real manufacturers by product type (first matching rule wins; aisle "*" matches any).
# Generic product names only: no model numbers or specifications are attributed to them.
REAL_BRANDS = [
    ("1", "Mildew-Resistant Interior Paint", "Zinsser"), ("1", "Stain-Blocking Primer", "KILZ"), ("1", "Mildew-Resistant Bath Primer", "Zinsser"),
    ("1", "Bonding Primer", "Zinsser"), ("1", "Drywall Primer", "KILZ"), ("1", "Shellac Primer", "Zinsser"),
    ("1", "Everyday Interior", "Glidden"), ("1", "Signature Interior", "Behr"), ("1", "Ultra Interior", "Benjamin Moore"),
    ("1", "Exterior Paint", "Behr"), ("1", "Ceiling Paint", "Glidden"), ("1", "Cabinet & Trim", "Behr"),
    ("2", "Painter's Tape", "ScotchBlue"), ("2", "Drop Cloth", "Trimaco"), ("2", "TSP Substitute", "Savogran"),
    ("2", "Stir Sticks", "Hearthstone"), ("2", "", "Wooster"),
    ("3", "Spackling", "DAP"), ("3", "Joint Compound", "USG Sheetrock"), ("3", "Drywall Tape", "USG Sheetrock"),
    ("3", "Drywall Panel", "USG Sheetrock"), ("3", "Moisture-Resistant Drywall", "USG Sheetrock"), ("3", "Sanding Sponge", "3M"),
    ("3", "", "Hyde"),
    ("4", "Silicone", "GE"), ("4", "Acrylic Latex Caulk", "DAP"), ("4", "Window & Door", "DAP"), ("4", "Caulk Gun", "Newborn"),
    ("4", "Caulk Removal", "Red Devil"), ("4", "Construction Adhesive", "Loctite"), ("4", "Wood Glue", "Titebond"),
    ("4", "Expanding Foam", "Great Stuff"), ("4", "Epoxy", "J-B Weld"),
    ("5", "Deck screws", "GRK"), ("5", "Drywall Anchors", "E-Z Ancor"), ("5", "Toggle", "TOGGLER"), ("5", "Picture Hanging", "Hillman"),
    ("5", "Concrete Screws", "Tapcon"), ("5", "", "Grip-Rite"),
    ("6", "Hinge", "National Hardware"), ("6", "Door Stop", "National Hardware"), ("6", "Cabinet Pulls", "Liberty"), ("6", "", "Kwikset"),
    ("7", "Hammer", "Estwing"), ("7", "Level", "Empire"), ("7", "Screwdriver", "Klein Tools"), ("7", "Wrench", "Crescent"),
    ("7", "Pliers", "Channellock"), ("7", "Stud Finder", "Zircon"), ("7", "Hacksaw", "Lenox"), ("7", "", "Stanley"),
    ("8", "Masonry", "Bosch"), ("8", "Spade", "Irwin"), ("8", "", "DeWalt"),
    ("9", "Voltage Tester", "Klein Tools"), ("9", "Wire Nuts", "Ideal"), ("9", "Electrical Wire", "Southwire"),
    ("9", "Extension Cord", "Southwire"), ("9", "", "Leviton"),
    ("10", "Bulbs", "Philips"), ("10", "Vanity", "Kichler"), ("10", "", "Lithonia Lighting"),
    ("11", "Flapper", "Fluidmaster"), ("11", "Fill Valve", "Fluidmaster"), ("11", "Supply Line", "Fluidmaster"), ("11", "Wax Ring", "Oatey"),
    ("11", "Plunger", "Korky"), ("11", "Drain Snake", "RIDGID"), ("11", "Thread Seal", "Oatey"),
    ("11", "Push-to-Connect", "SharkBite"), ("11", "PEX", "SharkBite"), ("11", "Shut-Off", "BrassCraft"), ("11", "Putty", "Oatey"),
    ("12", "Exhaust Fan", "Broan-NuTone"), ("12", "Toilet Seat", "Bemis"), ("12", "Shower", "Delta"), ("12", "", "Moen"),
    ("13", "Garbage Disposal", "InSinkErator"), ("13", "Backsplash", "Smart Tiles"), ("13", "Shelf Liner", "Con-Tact"), ("13", "", "Moen"),
    ("14", "Vinyl Plank", "Shaw"), ("14", "Laminate", "Pergo"), ("14", "Underlayment", "Roberts"), ("14", "Installation Kit", "Roberts"),
    ("14", "", "Alexandria Moulding"),
    ("15", "Porcelain", "Daltile"), ("15", "Subway", "Daltile"), ("15", "Grout Sealer", "Miracle Sealants"), ("15", "Grout Removal", "QEP"),
    ("15", "Spacers", "QEP"), ("15", "Trowel", "QEP"), ("15", "", "Custom Building Products"),
    ("16", "Tote", "Sterilite"), ("16", "Shelving Unit", "Edsal"), ("16", "Hooks", "Gladiator"),
    ("17", "Mildew Remover", "Tilex"), ("17", "Shop Vacuum", "Shop-Vac"),
    ("18", "Safety Glasses", "3M"), ("18", "Dust Masks", "3M"), ("18", "Gloves", "Mechanix Wear"), ("18", "Step Ladder", "Werner"),
    ("18", "Step Stool", "Cosco"),
    ("19", "Air Filter", "Filtrete"), ("19", "Smart Thermostat", "Google Nest"), ("19", "Programmable", "Honeywell Home"), ("19", "Heater", "Lasko"),
    ("20", "Pre-Hung Door", "Masonite"), ("20", "", "Frost King"),
    ("21", "Insulation", "Owens Corning"), ("21", "", "Quikrete"),
    ("22", "Deck", "Cabot"), ("22", "Paver", "Pavestone"),
    ("G1", "Landscape Fabric", "Dewitt"), ("G1", "Mulch", "Scotts"), ("G1", "", "Miracle-Gro"),
    ("G2", "Pruning", "Fiskars"), ("G2", "Wheelbarrow", "True Temper"), ("G2", "", "Ames"),
    ("G3", "Garden Hose", "Flexzilla"), ("G3", "Nozzle", "Gilmour"), ("G3", "Oscillating", "Melnor"), ("G3", "Drip", "Rain Bird"),
    ("G4", "Weed", "Roundup"), ("G4", "Ant", "Raid"), ("G4", "", "Scotts"),
    ("G5", "Gas Push Mower", "Snapper"), ("G5", "Self-Propelled", "Toro"), ("G5", "56V", "EGO"), ("G5", "Hedge", "Black+Decker"),
    ("G5", "Sharpener", "Oregon"),
]
FICTIONAL_HOUSE = "Hearth Basics"
HOUSE = "Hearthstone"


def real_brand(aisle: str, name: str, brand: str) -> str:
    if brand == FICTIONAL_HOUSE:
        return HOUSE
    for rule_aisle, pattern, real in REAL_BRANDS:
        if rule_aisle in ("*", aisle) and pattern.lower() in name.lower():
            return real
    return HOUSE


def build(fictional: bool = False):
    rng = random.Random(20261020)
    bays: dict[str, int] = {}
    products = []
    names = [(brand if fictional else real_brand(aisle, name, brand), name) for aisle, brand, name, *_ in P]
    for index, (aisle, brand, name, size, price, description, keywords) in enumerate(P):
        if not fictional:
            brand = real_brand(aisle, name, brand)
            # Product lines named in this file ("Everyday", "Signature", "Ultra") are not the
            # brands' own lines: keep only the generic product description.
            name = name.replace("Everyday ", "").replace("Signature ", "").replace("Ultra ", "")
        if names.count(names[index]) > 1:
            name = f"{name}, {size}"                          # sizes of one product: tell them apart by name
        bays[aisle] = bays.get(aisle, 0) + 1
        bay = min(12, 1 + (bays[aisle] - 1) // 2)              # two products per bay, up to 12 bays
        products.append({
            "sku": f"{100100 + index * 7}",
            "name": f"{brand} {name}", "brand": brand, "size": size, "price": price,
            "department": AISLES[aisle], "aisle": aisle, "bay": bay,
            "location": f"aisle {aisle}, bay {bay}" if not aisle[0].isalpha() else
                        f"{'garden center' if aisle.startswith('G') else 'lumber yard'} section {aisle}, bay {bay}",
            "stock": rng.choice([0, 3, 6, 9, 14, 22, 30, 48]) if price < 200 else rng.choice([0, 2, 4, 7]),
            "description": description, "keywords": keywords + [brand.lower()],
        })
    return products


def layout():
    """A floor plan in plan units (100 x 64): main-floor aisles run front to back;
    garden center on the left, lumber yard on the right, entrance and checkouts at the front."""
    aisles = []
    for i in range(1, 23):
        x = 14 + (i - 1) * 3.2
        aisles.append({"id": str(i), "label": AISLES[str(i)], "x": round(x, 1), "y": 12, "w": 2.2, "h": 34})
    garden = [{"id": f"G{i}", "label": AISLES[f"G{i}"], "x": 1.5, "y": 4 + (i - 1) * 9.4, "w": 9, "h": 8} for i in range(1, 6)]
    lumber = [{"id": f"L{i}", "label": AISLES[f"L{i}"], "x": 88.5, "y": 6 + (i - 1) * 14, "w": 10, "h": 12} for i in range(1, 4)]
    return {"store": STORE["name"], "width": 100, "height": 64, "aisles": aisles + garden + lumber,
            "areas": [{"label": "Garden", "x": 0.5, "y": 2, "w": 11, "h": 50},
                      {"label": "Lumber", "x": 87.5, "y": 2, "w": 12, "h": 50},
                      {"label": "Checkout", "x": 30, "y": 52, "w": 40, "h": 4}],
            "entrance": {"label": "Entrance", "x": 50, "y": 62}}


if __name__ == "__main__":
    here = Path(__file__).parent
    products = build(fictional="--fictional-brands" in sys.argv)
    (here / "catalog.json").write_text(json.dumps({"store": STORE, "aisles": AISLES, "products": products,
                                                   "notice": "Simulated store: prices, stock and locations are illustrative."}, indent=1))
    (here / "layout.json").write_text(json.dumps(layout(), indent=1))
    print(len(products), "products,", len(AISLES), "aisles")
