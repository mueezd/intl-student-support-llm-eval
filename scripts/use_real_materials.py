"""Switch this project from demo to the team's real materials (works on Windows, macOS and Linux).

  python scripts/use_real_materials.py                 # install real materials, set mode: real
  python scripts/use_real_materials.py --provisional   # the same, and set provisional: true (run before every sign-off exists)

What it does:
1. removes every demo and derived file (same as scripts/clean_demo.py; your own files in data/raw are kept);
2. copies real_materials/materials/* into materials/ and real_materials/config/* into config/;
3. resets every item of config/freeze_checklist.yaml to done: false (the demo marks them done; tick them as they are really done);
4. sets mode: real in config/config.yaml (and provisional: true with --provisional).
It never touches .env, data/raw or the survey files. To go back to the demo, use a fresh copy of the project.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "real_materials"
if not (SRC / "materials").exists():
    sys.exit("real_materials/materials not found: unzip the project again or ask for the materials build.")
subprocess.run([sys.executable, str(ROOT / "scripts/clean_demo.py")], check=True)
n = 0
for sub in ("materials", "config"):
    for f in (SRC / sub).rglob("*"):
        if f.is_file():
            dst = ROOT / sub / f.relative_to(SRC / sub)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst); n += 1
fz = ROOT / "config/freeze_checklist.yaml"   # the demo marks every item done; real items start not done
fz.write_text(re.sub(r"done: true", "done: false", fz.read_text(encoding="utf-8")), encoding="utf-8")
cfg = ROOT / "config/config.yaml"
t = cfg.read_text(encoding="utf-8")
t = re.sub(r"(?m)^mode: \w+", "mode: real", t)
if "--provisional" in sys.argv:
    t = re.sub(r"(?m)^provisional: \w+", "provisional: true", t)
cfg.write_text(t, encoding="utf-8")
print(f"Installed {n} real material and config files. mode: real" + (", provisional: true" if "--provisional" in sys.argv else ""))
print("Next: fill ethics_ref in config/config.yaml, put the survey export in data/raw/, check config/llm.yaml, then "
      "python scripts/test_llm.py and python scripts/run_all.py")
