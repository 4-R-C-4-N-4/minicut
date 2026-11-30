"""`minicut setup/serve/demo`: pinned downloads, config, server argv. No network, no GPU."""
import hashlib
import io
import json
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minicut import cli, release  # noqa: E402

PAYLOAD = b"minicut-test-bytes" * 1000


def pin(data=PAYLOAD, name="model.gguf"):
    return {"repo": "x/y", "revision": "abc", "file": name,
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


class Opener:
    def __init__(self, data):
        self.data, self.urls = data, []

    def __call__(self, url, timeout):
        self.urls.append(url)
        return io.BytesIO(self.data)


def quiet(*_a, **_k):
    pass


def test_released_pins_are_the_evaluated_bytes():
    assert release.ADAPTER["sha256"] == "15a3406774eb85b81efaf0e325e23d05d5f6c25df7b3a798497ca6efa51a25e9"
    assert release.BASE["sha256"] == "ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd"
    # the base is pinned to an immutable revision, not a moving branch
    assert len(release.BASE["revision"]) == 40
    assert release.url_for(release.BASE) == (
        "https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/resolve/"
        "8ad02b786ab81e33d465e1c80562640c55ab2877/MiniCPM5-2B-Q4_K_M.gguf")


def test_fetch_downloads_verifies_then_reuses_without_network():
    p = pin()
    opener = Opener(PAYLOAD)
    path = release.fetch(p, log=quiet, opener=opener)
    assert path.read_bytes() == PAYLOAD and len(opener.urls) == 1
    assert opener.urls[0] == "https://huggingface.co/x/y/resolve/abc/model.gguf"
    again = Opener(b"")
    assert release.fetch(p, log=quiet, opener=again) == path and again.urls == []


def test_fetch_mismatch_leaves_nothing():
    p = pin()
    bad = PAYLOAD[:-1] + b"!"
    with pytest.raises(release.SetupError, match="does not match"):
        release.fetch(p, log=quiet, opener=Opener(bad))
    models = release.data_home() / "models"
    assert list(models.iterdir()) == []


def test_fetch_replaces_same_size_corrupt_copy():
    p = pin()
    target = release.data_home() / "models" / p["file"]
    target.parent.mkdir(parents=True)
    target.write_bytes(PAYLOAD[:-1] + b"!")
    opener = Opener(PAYLOAD)
    assert release.fetch(p, log=quiet, opener=opener).read_bytes() == PAYLOAD
    assert len(opener.urls) == 1


def _fake_files(tmp_path):
    files = {}
    for name in ("llama-server", "base.gguf", "lora.gguf"):
        f = tmp_path / name
        f.write_bytes(b"x")
        files[name] = f
    return files


def test_setup_with_local_files_writes_config_and_serve_argv(tmp_path):
    f = _fake_files(tmp_path)
    with redirect_stdout(io.StringIO()):
        assert cli.main(["setup", "--llama-server", str(f["llama-server"]), "--base", str(f["base.gguf"]),
                         "--adapter", str(f["lora.gguf"]), "--port", "18555"]) == 0
    cfg = release.load_config()
    assert release.server_argv(cfg) == [
        str(f["llama-server"]), "-m", str(f["base.gguf"]), "--jinja", "-c", "2048", "-np", "1",
        "-ngl", "all", "--host", "127.0.0.1", "--port", "18555", "--lora", str(f["lora.gguf"])]
    assert cli.default_llm_url() == "http://127.0.0.1:18555"


def test_setup_stock_cpu_has_no_lora(tmp_path):
    f = _fake_files(tmp_path)
    with redirect_stdout(io.StringIO()):
        assert cli.main(["setup", "--llama-server", str(f["llama-server"]), "--base", str(f["base.gguf"]),
                         "--stock", "--cpu"]) == 0
    argv = release.server_argv(release.load_config())
    assert "--lora" not in argv and argv[argv.index("-ngl") + 1] == "0"


def test_env_url_wins_and_default_without_setup(monkeypatch):
    assert cli.default_llm_url() == cli.DEFAULT_LLM_URL
    monkeypatch.setenv("MINICUT_LLM_URL", "http://h:1")
    assert cli.default_llm_url() == "http://h:1"


def test_serve_without_setup_is_an_error(capsys):
    assert cli.main(["serve"]) == 2
    assert "minicut setup" in capsys.readouterr().err


def test_setup_without_llama_server_is_an_error(monkeypatch, capsys):
    monkeypatch.setattr(release, "find_llama_server", lambda: None)
    assert cli.main(["setup"]) == 2
    assert "llama-server not found" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_demo_writes_a_30s_clip(tmp_path):
    out = io.StringIO()
    with redirect_stdout(out):
        assert cli.main(["demo", str(tmp_path / "d")]) == 0
    from minicut.probe import probe_file
    p = probe_file(tmp_path / "d" / "clip.mp4")
    assert abs(p.duration_s - 30.0) < 0.1 and (p.width, p.height) == (640, 360) and p.has_audio
    for request, _ in release.DEMO_REQUESTS:
        assert request in out.getvalue()
