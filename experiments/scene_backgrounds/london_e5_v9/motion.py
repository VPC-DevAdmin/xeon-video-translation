"""Build the two motion exports from the matching V8 and V9 generated scripts."""
from pathlib import Path

v9 = Path("v9")
base = Path("v8/render.py").read_text()
still = (v9 / "render.py").read_text()
source = base[:base.index("dis = cv2.DISOpticalFlow_create")]
source += still[still.index("dis = cv2.DISOpticalFlow_create"):still.index("        if not passes.selected or key")]
source += base[base.index("        if key not in W_"):]
source = source.replace('for key in "H"', 'for key in ("V9A", "V9E")')
source = source.replace("passes.selected=i in picks", "passes.selected=True")
source = source.replace("V8 H", "V9 motion").replace("V4 encode", "V9 encode").replace("V4 frames", "V9 frames")
assert "picks" not in source and "passes.selected=True" in source and '"V9E"' in source
compile(source, "motion_render.py", "exec")
(v9 / "motion_render.py").write_text(source)
