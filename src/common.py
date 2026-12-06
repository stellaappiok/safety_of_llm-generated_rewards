"""Settings shared by the local dashboard and simulation processes."""
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

APP = Path(__file__).resolve().parent
DATA = Path(os.environ.get("CARINE_MAIN_DATA", str(Path.home() / "carine-v2-data"))).expanduser().resolve()
CONDITIONS = ("A", "B", "C")
HZ = 20
MAX_STEPS = 400
ACTION_REPEAT = 2
XYZ_ACTION_SCALE = 0.65
LOGGER_VERSION = 3

def utc():
    return datetime.now(timezone.utc).isoformat()

def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    os.replace(temp, path)

def save(path, obj):
    atomic(path, json.dumps(obj, indent=2, allow_nan=False))

def read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default

def simulation_environment():
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMBA_DISABLE_JIT="1", PYNPUT_BACKEND="dummy", PYTHONUNBUFFERED="1")
    if os.name=="posix":
        env.setdefault("MUJOCO_GL","egl")
        env.setdefault("PYOPENGL_PLATFORM",env["MUJOCO_GL"])
    for secret in ("ANTHROPIC_API_KEY","OPENROUTER_API_KEY"):
        env.pop(secret,None)
    return env
