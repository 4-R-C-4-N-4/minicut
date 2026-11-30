"""`minicut setup` / `minicut serve` / `minicut demo`: the released model and its server.

The tuned adapter is only meaningful behind MiniCut (system prompt, few-shot turns,
GBNF grammar, thinking off), so the application owns fetching and serving it:

- `minicut setup` downloads the stock MiniCPM5-2B Q4_K_M base (openbmb, pinned revision)
  and the MiniCut LoRA adapter, checks both SHA-256 pins, finds llama-server and writes
  one config file.
- `minicut serve` runs llama-server in the foreground with the flags the release was
  evaluated with. `minicut REQUEST FILE...` then talks to it by default.
- `minicut demo DIR` writes a practice clip and prints requests to try.

Server flags mirror the evaluator (`training/evaluate_pilot.py` / `eval/release`):
`--jinja -ngl all -c 2048 -np 1` plus `--lora ADAPTER`; greedy decoding, thinking off and
the grammar travel in each request (`minicut/llm/client.py`).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PORT = 18090
SERVER_FLAGS = ["--jinja", "-c", "2048", "-np", "1"]

# The exact bytes the v1 development and release results were measured with.
BASE = {
    "repo": "openbmb/MiniCPM5-2B-GGUF",
    "revision": "8ad02b786ab81e33d465e1c80562640c55ab2877",
    "file": "MiniCPM5-2B-Q4_K_M.gguf",
    "sha256": "ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd",
    "bytes": 1561318368,
}
ADAPTER = {
    "repo": "4rc4n4/minicut-minicpm5-2b-GGUF",
    "revision": "main",
    "file": "minicut-v1-minicpm5-2b-lora.gguf",
    "sha256": "15a3406774eb85b81efaf0e325e23d05d5f6c25df7b3a798497ca6efa51a25e9",
    "bytes": 100507584,
}


class SetupError(RuntimeError):
    """Download, configuration or server problem; print and stop."""


@dataclass(frozen=True)
class Config:
    base: Path
    adapter: Path | None
    llama_server: Path
    port: int = DEFAULT_PORT
    cpu: bool = False

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


# --- locations ---------------------------------------------------------------------------

def _xdg(var: str, fallback: str) -> Path:
    value = os.environ.get(var)
    return (Path(value) if value else Path.home() / fallback) / "minicut"


def config_path() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config") / "config.json"


def data_home() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share")


# --- config ------------------------------------------------------------------------------

def load_config(path: Path | None = None) -> Config:
    path = path or config_path()
    try:
        raw = json.loads(path.read_text())
        cfg = Config(base=Path(raw["base"]),
                     adapter=Path(raw["adapter"]) if raw.get("adapter") else None,
                     llama_server=Path(raw["llama_server"]),
                     port=int(raw.get("port", DEFAULT_PORT)), cpu=bool(raw.get("cpu", False)))
    except FileNotFoundError:
        raise SetupError(f"no MiniCut config at {path}; run: minicut setup") from None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SetupError(f"cannot read {path}: {exc}") from None
    for label, file in (("base", cfg.base), ("adapter", cfg.adapter),
                        ("llama_server", cfg.llama_server)):
        if file is not None and not file.is_file():
            raise SetupError(f"{path}: {label} not found: {file}; run: minicut setup")
    return cfg


def write_config(cfg: Config, path: Path | None = None) -> Path:
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "base": str(cfg.base), "adapter": str(cfg.adapter) if cfg.adapter else None,
        "llama_server": str(cfg.llama_server), "port": cfg.port, "cpu": cfg.cpu,
    }, indent=2) + "\n")
    return path


def configured_url() -> str | None:
    """The server `minicut serve` runs, if setup has been done."""
    try:
        raw = json.loads(config_path().read_text())
        return f"http://127.0.0.1:{int(raw.get('port', DEFAULT_PORT))}"
    except (OSError, ValueError, TypeError):
        return None


def find_llama_server() -> Path | None:
    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)
    guess = Path.home() / "programs" / "llama.cpp" / "build" / "bin" / "llama-server"
    return guess if guess.is_file() else None


# --- pinned downloads --------------------------------------------------------------------

def url_for(pin: dict) -> str:
    return f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{pin['file']}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def fetch(pin: dict, log=_log, opener=None) -> Path:
    """The pinned file under the XDG data dir, downloaded once and always hash-checked.

    A file whose SHA-256 differs from the pin is never used: a partial, corrupt or
    substituted download fails here instead of becoming the model MiniCut drives."""
    target = data_home() / "models" / pin["file"]
    if target.is_file() and target.stat().st_size == pin["bytes"]:
        log(f"checking {target} ...")
        if sha256_file(target) == pin["sha256"]:
            return target
        log("  checksum mismatch; downloading again")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    url = url_for(pin)
    log(f"downloading {url} ({pin['bytes'] / 2**20:.0f} MiB) ...")
    digest, done, shown = hashlib.sha256(), 0, -1
    try:
        with (opener or urllib.request.urlopen)(url, timeout=60) as resp, part.open("wb") as out:
            for block in iter(lambda: resp.read(1 << 20), b""):
                out.write(block)
                digest.update(block)
                done += len(block)
                pct = done * 100 // max(pin["bytes"], 1)
                if pct // 10 != shown:
                    shown = pct // 10
                    log(f"  {pct:3d}%")
    except (urllib.error.URLError, OSError) as exc:
        part.unlink(missing_ok=True)
        raise SetupError(f"download failed: {url}: {exc}") from None
    if digest.hexdigest() != pin["sha256"]:
        part.unlink(missing_ok=True)
        raise SetupError(f"{url} does not match the pinned SHA-256 {pin['sha256']}")
    part.replace(target)
    return target


# --- server ------------------------------------------------------------------------------

def server_argv(cfg: Config) -> list[str]:
    argv = [str(cfg.llama_server), "-m", str(cfg.base), *SERVER_FLAGS,
            "-ngl", "0" if cfg.cpu else "all", "--host", "127.0.0.1", "--port", str(cfg.port)]
    if cfg.adapter:
        argv += ["--lora", str(cfg.adapter)]
    return argv


# --- commands ----------------------------------------------------------------------------

def setup(args) -> int:
    llama = Path(args.llama_server).expanduser() if args.llama_server else find_llama_server()
    if llama is None or not llama.is_file():
        raise SetupError("llama-server not found; install llama.cpp "
                         "(https://github.com/ggml-org/llama.cpp) or pass --llama-server PATH")
    base = Path(args.base).expanduser().resolve() if args.base else fetch(BASE)
    if args.stock:
        adapter = None
    elif args.adapter:
        adapter = Path(args.adapter).expanduser().resolve()
    else:
        adapter = fetch(ADAPTER)
    for label, file in (("base", base), ("adapter", adapter)):
        if file is not None and not file.is_file():
            raise SetupError(f"{label} not found: {file}")
    cfg = Config(base=base, adapter=adapter, llama_server=llama.resolve(),
                 port=args.port, cpu=args.cpu)
    path = write_config(cfg)
    print(f"wrote {path}")
    print(f"  base:         {cfg.base}")
    print(f"  adapter:      {cfg.adapter or '(none: stock model)'}")
    print(f"  llama-server: {cfg.llama_server} ({'CPU' if cfg.cpu else 'GPU'})")
    print("next: run `minicut serve` in one terminal, then for example:")
    print('  minicut "remove 5 to 12 seconds" clip.mp4 --preview')
    return 0


def serve(args) -> int:
    cfg = load_config()
    argv = server_argv(cfg)
    print("$ " + " ".join(argv), file=sys.stderr)
    try:
        return subprocess.call(argv)
    except KeyboardInterrupt:
        return 0


DEMO_REQUESTS = [
    ("keep only 5 to 12 seconds of clip.mp4", "trim: a new 7-second file"),
    ("remove 5 to 12 seconds from clip.mp4", "cut_out: a new 23-second file"),
    ("make clip.mp4 twice as fast", "speed: a new 15-second file"),
    ("mute clip.mp4", "mute: same picture, no audio"),
    ("trim clip.mp4", "clarify: it asks which seconds (exit code 3)"),
]


def demo(args) -> int:
    folder = Path(args.folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    clip = folder / "clip.mp4"
    if not clip.exists():
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise SetupError("ffmpeg not found on PATH")
        subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
                        "-t", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-shortest", str(clip)], check=True)
    print(f"practice clip: {clip} (30 s, 640x360, with a tone)")
    print(f"cd {folder}")
    for request, expect in DEMO_REQUESTS:
        print(f'minicut "{request}" clip.mp4    # {expect}')
    print("Add --preview to see the plan without writing a file. Sources are never modified.")
    return 0


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="minicut", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("setup", help="download the pinned model files and write the config")
    s.add_argument("--llama-server", help="path to llama-server (default: PATH, then ~/programs/llama.cpp)")
    s.add_argument("--base", help="use this MiniCPM5-2B GGUF instead of downloading the pinned one")
    s.add_argument("--adapter", help="use this LoRA GGUF instead of downloading the release")
    s.add_argument("--stock", action="store_true", help="no adapter: serve the stock model")
    s.add_argument("--cpu", action="store_true", help="run llama-server on CPU (-ngl 0)")
    s.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"server port (default {DEFAULT_PORT})")
    sub.add_parser("serve", help="run llama-server with the configured model (foreground)")
    d = sub.add_parser("demo", help="write a practice clip and print requests to try")
    d.add_argument("folder", nargs="?", default="minicut-demo")
    args = ap.parse_args(argv)
    try:
        return {"setup": setup, "serve": serve, "demo": demo}[args.command](args)
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
