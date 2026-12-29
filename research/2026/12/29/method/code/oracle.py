"""Four-second Cushion oracle for one-proposal material inversion."""

import atexit
import ctypes
import hashlib
from importlib import import_module
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading

import numpy as np


_SOURCE = Path(__file__).resolve()
_RESEARCH = _SOURCE.parents[2]
_COUPLED = _RESEARCH / "2026-12-29-coupled"
_ENGINE = _RESEARCH.parents[1] / "cinematic-vehicle-dynamics" / "cinematic_vehicle_dynamics"
_ENGINE_MODULES = ("__init__", "chassis", "contact", "engine", "impact", "rollover", "tread")
_FILES = {
    "oracle.py": _SOURCE,
    "coupled/code/layer128.cpp": _COUPLED / "code/layer128.cpp",
    "coupled/cushion/solve.json": _COUPLED / "cushion/solve.json",
    "coupled/scan.json": _COUPLED / "scan.json",
    **{f"engine/{name}.py": _ENGINE / f"{name}.py" for name in _ENGINE_MODULES},
}
_FLAGS = ("-std=c++17", "-O3", "-shared", "-fPIC")
_PARAMETERS = tuple(  # C++ pairrun_roof parameter order.
    "mass spring damper arm trip mu yield_n shock shell top roof_c pair bending "
    "rimstop wall limit pairk pairc friction witness front rear esc scuttle front_b "
    "rear_b grip grip_b hardstop header link facets impulse".split()
)
_MATERIAL = ("top", "roof_c", "yield_n")
_FRAMES = 480
_CHECKPOINT = 339
_RATES = (4800, 9600)
_ABI = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_void_p] * 3


def _read_sources():
    return {name: path.read_bytes() for name, path in _FILES.items()}


def _hashes(sources):
    return {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}


def dependencies():
    """Return the source hashes and toolchain identity to include in a seal."""
    compiler = shutil.which("c++")
    if compiler is None:
        raise RuntimeError("The Cushion oracle requires a C++17 compiler (c++).")
    return {
        "sources": _hashes(_read_sources()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "compiler": subprocess.check_output([compiler, "--version"], text=True).strip(),
        "compile_flags": list(_FLAGS),
    }


def _checkpoint_source(source):
    # Record engagement inside the solve, before the 120 Hz outputs aggregate it.
    edits = {
        "struct RoofContact {": """static thread_local bool oracle_before_checkpoint, oracle_early_roof;
struct RoofContact {""",
        "  // Solve the massless roof in its inward axis.": """  oracle_early_roof |= oracle_before_checkpoint;
  // Solve the massless roof in its inward axis.""",
        " for(int step=0;step<4800*sub;step++){": f""" static thread_local Car saved[2][2];
 static thread_local bool ready[2]={{}};
 const int slot=sub==4?0:1;
 const bool reuse=ready[slot];
 oracle_before_checkpoint=!reuse;
 oracle_early_roof=false;
 if(reuse){{cars[0]=saved[slot][0];cars[1]=saved[slot][1];}}
 const int boundary={10 * _CHECKPOINT}*sub;
 for(int step=reuse?boundary:0;step<4800*sub;step++){{
  if(step==boundary){{
   oracle_before_checkpoint=false;
   if(!reuse && !oracle_early_roof){{
    saved[slot][0]=cars[0]; saved[slot][1]=cars[1]; ready[slot]=true;
   }}
  }}""",
    }
    for marker, replacement in edits.items():
        if source.count(marker) != 1:
            raise RuntimeError(f"Unexpected Cushion kernel layout at {marker!r}")
        source = source.replace(marker, replacement)
    return source + '\nextern "C" int oracle_prefix_safe(){ return !oracle_early_roof; }\n'


def _load_engine(directory, sources):
    package = directory / "engine"
    package.mkdir()
    for name in _ENGINE_MODULES:
        (package / f"{name}.py").write_bytes(sources[f"engine/{name}.py"])
    # All engine imports are relative. Use a private package instead of changing
    # sys.path or sharing a previously imported vehicle engine with the caller.
    name = "_" + directory.name
    spec = importlib.util.spec_from_file_location(name, package / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return tuple(import_module(f"{name}.{part}") for part in ("impact", "contact", "rollover", "tread"))


def _commands(impact, driver, gain):
    # Match coupled/code/model.py's driver generation and 4 s extraction.
    drivers = (
        driver(3.34, -3.45, 24., .135, lanes=((.60, 1.82, -1.95 + gain), (1.82, 3.12, -3.85))),
        driver(0., 0., 24.05, .135, lanes=((1.55, 2.50, .70),)),
    )
    tracks, *_ = impact.simulate(drivers, False, 1200, 5)
    init = []
    commands = np.zeros((4800, 4))
    for index, track in enumerate(tracks):
        points = np.array(track)[1020:5821]
        state_columns = [1, 2, 14, 3, 12, 13]
        derivative_columns = state_columns[:4]
        init.extend(points[0, state_columns])
        init.extend((points[1, derivative_columns] - points[0, derivative_columns]) * 1200)
        commands[:, 2 * index] = points[:-1, 7]
        commands[:, 2 * index + 1] = .135
    return np.array(init), commands


def _fingerprint(args, hz):
    digest = hashlib.sha256(str(hz).encode())
    for array in args:
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.digest()


def _cleanup(directory, pid):
    if os.getpid() == pid:
        shutil.rmtree(directory, ignore_errors=True)


class _Session:
    def __init__(self, sources, hashes):
        self.pid = os.getpid()
        self.directory = Path(tempfile.mkdtemp(prefix="cushion_oracle_"))
        atexit.register(_cleanup, self.directory, self.pid)
        self.hashes = hashes
        self.compiler = shutil.which("c++")
        if self.compiler is None:
            raise RuntimeError("The Cushion oracle requires a C++17 compiler (c++).")
        self.kernel_source = sources["coupled/code/layer128.cpp"].decode()
        self.kernels = {}
        self.params = json.loads(sources["coupled/cushion/solve.json"])
        if tuple(self.params[k] for k in ("steer", "speed", "pedal", "height", "facets")) != (1, 0, 1, 0, 2):
            raise RuntimeError("Cushion setup no longer matches the oracle's fixed input construction.")
        impact, contact, rollover, tread = _load_engine(self.directory, sources)
        self.init, self.commands = _commands(impact, contact.Driver, self.params["gain"])
        self.rim, self.hub = tread.ring(), tread.HUB.copy()
        self.nodes = np.array(json.loads(sources["coupled/scan.json"])["nodes"])[:, :3].copy()
        self.nodes[:, 2] -= .56
        curb = rollover.Curb()
        ns, _ = tread.planes(curb, rollover.curb_geometry(curb))
        pairs = ((0, 4), (1, 4), (2, 4), (3, 4), (0, 2), (0, 3), (1, 2), (1, 3))
        self.normals = np.vstack([ns, [ns[i] + ns[j] for i, j in pairs]])
        self.normals /= np.linalg.norm(self.normals, axis=1, keepdims=True)
        self.bounds = (rollover.curb_vertices(curb) @ self.normals.T).max(0)
        self.expected = {hz: self._signature(self._args(1, 1, 14), hz) for hz in _RATES}

    def _args(self, a, b, x):
        material = dict(top=self.params["top"] * a, roof_c=self.params["roof_c"] * b, yield_n=1000 * x)
        settings = self.params | material
        params = np.array([settings[name] for name in _PARAMETERS], dtype="d")
        args = (self.init, self.commands, params, self.rim, self.hub, self.normals, self.bounds, self.nodes)
        shapes = ((20,), (4800, 4), (len(_PARAMETERS),), (480, 3), (4, 3), (14, 3), (14,), (16, 3))
        if any(arr.shape != shape or arr.dtype != np.float64 or not arr.flags.c_contiguous
               for arr, shape in zip(args, shapes)):
            raise RuntimeError("Cushion oracle inputs do not match the native ABI.")
        return args

    @staticmethod
    def _signature(args, hz):
        init, commands, params, *geometry = args
        indices = [i for i, name in enumerate(_PARAMETERS) if name not in _MATERIAL]
        return _fingerprint((init, commands, params[indices], *geometry), hz)

    def _kernel(self, full):
        if full not in self.kernels:
            stem = "original" if full else "checkpoint"
            source = self.directory / f"{stem}.cpp"
            source.write_text(self.kernel_source if full else _checkpoint_source(self.kernel_source))
            binary = source.with_suffix(".so")
            subprocess.run([self.compiler, *_FLAGS, str(source), "-o", str(binary)], check=True)
            lib = ctypes.CDLL(str(binary))
            lib.pairrun_roof.argtypes = _ABI
            lib.pairrun_roof.restype = None
            if not full:
                lib.oracle_prefix_safe.argtypes = []
                lib.oracle_prefix_safe.restype = ctypes.c_int
            self.kernels[full] = lib
        return self.kernels[full]

    def run(self, a, b, x, hz, full):
        args = self._args(a, b, x)
        if self._signature(args, hz) != self.expected[hz]:
            raise RuntimeError("Cushion non-roof input fingerprint changed; checkpoint rejected.")
        kernel = self._kernel(full)
        out = np.zeros((_FRAMES, 104))
        duty = np.zeros((_FRAMES, 6))
        roof = np.zeros((_FRAMES, 2, 16, 16))
        kernel.pairrun_roof(*(v.ctypes.data for v in args), len(self.normals), hz // 1200,
                            out.ctypes.data, duty.ctypes.data, roof.ctypes.data)
        if (not full and not kernel.oracle_prefix_safe()) or np.any(roof[:_CHECKPOINT, :, :, 1]):
            raise RuntimeError("Roof contact preceded the F339 checkpoint.")
        if full and not np.any(roof[_CHECKPOINT, :, :, 1]):
            raise RuntimeError("The full solve did not produce roof load in the F339 window.")
        return out[_CHECKPOINT:], duty[_CHECKPOINT:], roof[_CHECKPOINT:]


_session = None
_lock = threading.Lock()


def _after_fork():
    global _session, _lock
    _session = None
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_after_fork)


def run(a, b, x, hz, full=False):
    """Return state, duty and roof-node histories starting at frame 339."""
    global _session
    if hz not in _RATES or not (.65 <= a <= 1.35 and .65 <= b <= 1.35 and 8 <= x <= 28):
        raise ValueError("Expected 4800/9600 Hz, roof scales in [0.65, 1.35] and yield in [8, 28] kN.")
    hz = int(hz)
    with _lock:
        sources = _read_sources()
        hashes = _hashes(sources)
        if _session is None:
            _session = _Session(sources, hashes)
        elif hashes != _session.hashes:
            changed = ", ".join(name for name in hashes if hashes[name] != _session.hashes.get(name))
            raise RuntimeError(f"Cushion oracle dependencies changed: {changed}")
        return _session.run(a, b, x, hz, full)


def sample(a, b, x, hz):
    """Return the maximum permanent roof displacement of car A in millimetres."""
    out, _, roof = run(a, b, x, hz)
    if not np.isfinite(out).all() or not np.any(roof[0, 0, :, 1]):
        raise RuntimeError("Invalid Cushion result or no car A roof load at the F339 window.")
    return float(out[:, 52:68].max() * 1000)
