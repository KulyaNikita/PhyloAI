"""The data folder and the bundled model checksum manifests."""
import hashlib
import io
import sys
from pathlib import Path

import pytest

from phyloai import models, paths


def test_phyloai_data_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("PHYLOAI_DATA", str(tmp_path))
    assert paths.data_dir() == tmp_path
    assert paths.models_dir() == tmp_path / "models"
    assert paths.detector_path() == tmp_path / "ModelDetector.h5"


def test_default_data_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("PHYLOAI_DATA", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    if sys.platform == "darwin":
        assert paths.data_dir() == Path.home() / "Library" / "Application Support" / "phyloai"
    else:
        assert paths.data_dir() == tmp_path / "phyloai"


def test_manifests_are_bundled_and_unchanged():
    for name, sha256, files in (("protein_models.SHA256SUMS", models.MANIFEST_SHA256, 105),
                                ("six_state_la_models.SHA256SUMS",
                                 "edd16cfb8abf3f12026718dfb5afcee40032dde5053d9f2e92cc39b3bd9dcbb1", 19),
                                ("nucleotide_models.SHA256SUMS",
                                 "4ead0cec7a7f6f6f815bca99411ada1dee4c4fbb1a290e1509d30dd3d8a827a0", 7)):
        data = models.manifest_file(name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha256
        assert len(data.decode().splitlines()) == files


def test_download_defaults_follow_data_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("PHYLOAI_DATA", str(tmp_path))
    args = models.build_parser().parse_args([])
    assert args.models == tmp_path / "models"
    assert args.detector == tmp_path / "ModelDetector.h5"
    assert args.family == "all" and not args.no_detector


def test_existing_detector_is_not_overwritten(tmp_path):
    target = tmp_path / "ModelDetector.h5"
    target.write_bytes(b"something else")
    try:
        models.download_detector(target)
    except ValueError as exc:
        assert "refusing to overwrite" in str(exc)
    else:
        raise AssertionError("a different existing file must not be accepted")
    assert target.read_bytes() == b"something else"


def test_download_default_families(monkeypatch, tmp_path):
    monkeypatch.setenv("PHYLOAI_DATA", str(tmp_path))
    calls = []
    monkeypatch.setattr(models, "download", lambda path, family: calls.append((path, family)))
    monkeypatch.setattr(models, "download_detector", lambda path: calls.append((path, "detector")))
    assert models.main([]) == 0
    assert calls == [(tmp_path / "models", name) for name in ("fisher", "6-state-la", "nucleotide")] + [
        (tmp_path / "ModelDetector.h5", "detector")
    ]


def test_nucleotide_download(monkeypatch, tmp_path):
    names = ("PhyloAI-GTR/saved_model.pb", "PhyloAI-RP-GTR.keras", "PhyloAI-RP-CW-GTR.keras")
    manifest = tmp_path / "checksums"
    manifest.write_text("".join(f"{hashlib.sha256(name.encode()).hexdigest()}  {name}\n" for name in names))
    monkeypatch.setitem(models.FAMILIES, "nucleotide",
                        (models.NUCLEOTIDE_RELEASE, "", manifest.name, models.digest(manifest), len(names)))
    monkeypatch.setattr(models, "manifest_file", lambda name: tmp_path / name)
    monkeypatch.setattr(models, "RETRY_WAITS", ())
    monkeypatch.setattr(models, "download_detector", lambda path: pytest.fail("unexpected ModelDetector download"))

    def request(method, path, **release):
        assert method == "DownloadModelInstanceVersion"
        assert release["modelSlug"] == "phyloai-nucleotide-models"
        assert release["versionNumber"] == 1
        assert path in names
        return io.BytesIO(path.encode())

    monkeypatch.setattr(models, "request", request)
    args = ["--family", "nucleotide", "--no-detector", "--models", str(tmp_path)]
    assert models.main(args) == 0
    for name in names:
        assert (tmp_path / name).read_bytes() == name.encode()

    monkeypatch.setattr(models, "request", lambda *a, **kw: pytest.fail("unexpected download"))
    assert models.main(args) == 0
    target = tmp_path / names[1]
    target.write_bytes(b"custom weights")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        models.main(args)
    assert target.read_bytes() == b"custom weights"
