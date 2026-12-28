"""`phyloai run` on the example alignment, with the downloaded networks.

Skipped unless the Fisher networks are in the data folder (`phyloai download-models --family fisher
--no-detector`, or set PHYLOAI_DATA) and ASTRAQ is installed. --substitution-model LG avoids ModelDetector.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from phyloai import paths

EXAMPLE = Path(__file__).resolve().parents[1] / "proteins.fasta"


@pytest.mark.skipif(not (paths.models_dir() / "PhyloAI-Fisher-LG" / "saved_model.pb").is_file(),
                    reason="Fisher networks not downloaded")
@pytest.mark.skipif(shutil.which("ASTRAQ") is None, reason="ASTRAQ not installed")
def test_run_lg_astraq(tmp_path):
    pytest.importorskip("tensorflow")
    output = tmp_path / "results"
    result = subprocess.run([sys.executable, "-m", "phyloai", "run", "--alignment", str(EXAMPLE),
                             "--substitution-model", "LG", "--method", "astraq", "--output", str(output)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    tree = (output / "astraq.tre").read_text()
    names = [line[1:].split()[0] for line in EXAMPLE.read_text().splitlines() if line.startswith(">")]
    assert all(name in tree for name in names)
    assert (output / "run_summary.json").is_file()


@pytest.mark.skipif(shutil.which("ASTRAQ") is None, reason="ASTRAQ not installed")
def test_run_nucleotide(tmp_path):
    pytest.importorskip("tensorflow")
    rp = paths.models_dir() / "PhyloAI-RP-GTR.keras"
    if not rp.is_file() or not (paths.models_dir() / "PhyloAI-GTR/saved_model.pb").is_file():
        pytest.skip("Nucleotide networks not downloaded")
    alignment = tmp_path / "gene.fna"
    alignment.write_text("".join(f">taxon{i}\n{'ACGT' * 25}{base * 10}\n"
                                 for i, base in enumerate("ACGTACGT")))
    output = tmp_path / "results"
    result = subprocess.run(
        [sys.executable, "-m", "phyloai", "run", "--alignment", str(alignment), "--output", str(output),
         "--detector", str(tmp_path / "missing.h5"), "--quartet-proportion", "0.5", "--batch-size", "5",
         "--rp-model", str(rp), "--rp-threshold", "0", "--softmax-filter", "0.3"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((output / "run_summary.json").read_text())
    assert summary["sequence_type"] == "DNA"
    gene = summary["alignments"][0]
    assert gene["network"] == "PhyloAI-GTR" and gene["length_transform"] == "raw"
    assert gene["sampled_quartets"] == gene["quartets"] == 35
