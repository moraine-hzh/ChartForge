"""One-command local launch. Install runtime packages into this folder only."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
env = ROOT / ".venv"
python = env / ("Scripts/python.exe" if os.name=="nt" else "bin/python")
requirements = ROOT / "studio/requirements.txt"

if __name__ == "__main__":
    if sys.version_info < (3,11):
        raise SystemExit("Use Python 3.11 or 3.12.")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(env)
    stamp = env / ".chartforge"
    signature = hashlib.sha256(requirements.read_bytes()).hexdigest()
    if not stamp.exists() or stamp.read_text().strip() != signature:
        subprocess.run([str(python),"-m","pip","install","--disable-pip-version-check","-r",
                        str(requirements)],cwd=ROOT,check=True)
        stamp.write_text(signature, encoding="ascii")
    print("邦多利谱面生成器   http://127.0.0.1:"+os.getenv("PORT","8765")+"/",flush=True)
    try:
        sys.exit(subprocess.call([str(python),"-m","studio"],cwd=ROOT))
    except KeyboardInterrupt:
        pass
