import hashlib
import json
import subprocess
from pathlib import Path
from threading import Barrier
from zipfile import ZipFile

import colab_compound
from colab_compound import monitor, stage, start, transfer


def test_staging_bounds_disk_use_and_retries_same_piece(tmp_path, monkeypatch):
    source = tmp_path / "input"
    payload = bytes(range(125))
    source.write_bytes(payload)
    monkeypatch.setattr(colab_compound, "CHUNK_BYTES", 13)
    monkeypatch.setattr(colab_compound.time, "sleep", lambda _: None)
    uploaded = {}
    attempts = []
    initial = Barrier(3, timeout=10)

    def call(command, local, remote, timeout):
        assert command == "upload" and timeout > 0
        if int(remote[-3:]) < 3:
            initial.wait()
            assert len(list(tmp_path.glob("sample.*"))) == 3
            initial.wait()
        data = Path(local).read_bytes()
        if remote.endswith(".004"):
            attempts.append(data)
            if len(attempts) == 1:
                raise subprocess.TimeoutExpired("upload", timeout)
        uploaded[remote] = data

    count, digest = transfer(call, source, "sample", tmp_path)
    assert count == 10 and digest == hashlib.sha256(payload).hexdigest()
    assert attempts == [payload[52:65]] * 2
    assert (
        b"".join(uploaded[f"content/sample.{i:03d}"] for i in range(count)) == payload
    )
    assert list(tmp_path.iterdir()) == [source] and source.read_bytes() == payload


def test_runtime_scripts(tmp_path):
    source = tmp_path / "data.npz"
    source.write_bytes(b"fake")
    calls = []

    def call(command, *args, **kwargs):
        calls.append(command)
        if command == "exec":
            code = kwargs["input"]
            compile(code, "remote", "exec")
            if "script=" in code:
                shell = code.split("script='''")[1].split("'''")[0]
                subprocess.run(["bash", "-n"], input=shell, text=True, check=True)

    stage(call, source)
    start(call, 10, 1)
    assert calls == ["upload", "upload", "exec", "exec"]


def test_collect(tmp_path):
    data = json.dumps({"step": 1, "train_loss": 3.0}) + "\n"

    def call(command, remote, target, **kwargs):
        assert command == "download"
        if remote.endswith("progress.log"):
            Path(target).write_text(data + "Reports ready\nExit=0\n")
        else:
            with ZipFile(target, "w") as z:
                if remote.endswith(".zip"):
                    for name in ("report.json", "nucleus/report.json"):
                        z.writestr(name, '{"generated":{"valid":1}}')
                    z.writestr("metrics.jsonl", data)
                else:
                    z.writestr("test", data)

    monitor(call, tmp_path)
    assert "bits per note" in (tmp_path / "loss.html").read_text()
    assert (tmp_path / "best.pt").exists()
