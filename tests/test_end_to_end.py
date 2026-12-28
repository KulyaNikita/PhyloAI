"""`phyloai run` on the example alignment, with the downloaded networks.

Skipped unless the Fisher networks are in the data folder (`phyloai download-models --family fisher
--no-detector`, or set PHYLOAI_DATA) and ASTRAQ is installed. --substitution-model LG avoids ModelDetector.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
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
@pytest.mark.parametrize("model,threshold", [("PhyloAI-RP-GTR.keras", "0"), ("PhyloAI-RP-CW-GTR.keras", None)])
def test_run_nucleotide(tmp_path, model, threshold):
    pytest.importorskip("tensorflow")
    rp = paths.models_dir() / model
    if not rp.is_file() or not (paths.models_dir() / "PhyloAI-GTR/saved_model.pb").is_file():
        pytest.skip("Nucleotide networks not downloaded")
    alignment = tmp_path / "gene.fna"
    alignment.write_text("".join(f">taxon{i}\n{'ACGT' * 25}{base * 10}\n"
                                 for i, base in enumerate("ACGTACGT")))
    output = tmp_path / "results"
    cutoff = ["--rp-threshold", threshold] if threshold is not None else []
    result = subprocess.run(
        [sys.executable, "-m", "phyloai", "run", "--alignment", str(alignment), "--output", str(output),
         "--detector", str(tmp_path / "missing.h5"), "--quartet-proportion", "0.5", "--batch-size", "5",
         "--rp-model", str(rp), *cutoff, "--softmax-filter", "0.3"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((output / "run_summary.json").read_text())
    assert summary["sequence_type"] == "DNA"
    gene = summary["alignments"][0]
    assert gene["network"] == "PhyloAI-GTR" and gene["length_transform"] == "raw"
    assert gene["sampled_quartets"] == 35
    assert gene["quartets"] + gene["rp_discarded_quartets"] == 35
    assert len((output / "quartets.qmc").read_text().splitlines()) == gene["quartets"]
    if threshold is None:
        assert summary["rp_threshold"] == 0.5
        assert 0 < gene["rp_discarded_quartets"] < 35
    else:
        assert gene["quartets"] == 35


@pytest.mark.skipif(shutil.which("ASTRAQ") is None, reason="ASTRAQ not installed")
def test_custom_dna_network(tmp_path):
    tf = pytest.importorskip("tensorflow")
    patterns = tf.keras.Input(shape=(256,))
    length = tf.keras.Input(shape=(1,))
    features = tf.keras.layers.Concatenate()([patterns, length])
    output = tf.keras.layers.Dense(3, activation="softmax")(features)
    model = tmp_path / "custom.keras"
    tf.keras.Model([patterns, length], output).save(model)
    alignment = tmp_path / "gene.fna"
    alignment.write_text("".join(f">taxon{i}\nACGT{base}\n" for i, base in enumerate("ACGTAC")))
    results = tmp_path / "results"
    subprocess.run([sys.executable, "-m", "phyloai", "run", "--alignment", str(alignment),
                    "--models", str(model), "--output", str(results)], check=True)
    summary = json.loads((results / "run_summary.json").read_text())
    assert summary["family"] == "custom"
    gene = summary["alignments"][0]
    assert gene["network"] == model.name and gene["substitution_model"] is None
    assert gene["quartets"] == 15


@pytest.mark.skipif(shutil.which("PolyMoSim") is None, reason="PolyMoSim not installed")
def test_train_rp(tmp_path):
    pytest.importorskip("tensorflow")
    if not (paths.models_dir() / "PhyloAI-GTR/saved_model.pb").is_file():
        pytest.skip("PhyloAI-GTR not downloaded")
    command = [sys.executable, "-m", "phyloai", "train-rp", "-sequence_type", "DNA",
               "--model", "GTR", "--epochs", "1"]
    weighted = tmp_path / "weighted"
    subprocess.run([*command, "--topology", "all", "--brlen_mode", "all", "--replicates", "2",
                    "--seqlen", "100", "--output_dir", str(weighted)], check=True)
    # Three topologies, ten resolved scenarios and two replicates. Stars are excluded.
    assert np.load(weighted / "trainFrequency.npy").shape == (60, 256)
    assert np.load(weighted / "trainLength.npy").shape == (60, 1)
    assert set(np.load(weighted / "trainCorrectness.npy")) == {0, 1}
    unweighted = tmp_path / "unweighted"
    subprocess.run([*command, "--no-class-weights", "--training-data", str(weighted / "trainFrequency.npy"),
                    "--length-data", str(weighted / "trainLength.npy"),
                    "--correctness-data", str(weighted / "trainCorrectness.npy"),
                    "--output_dir", str(unweighted)], check=True)
    assert (weighted / "PhyloAI-RP-CW-GTR.keras").stat().st_size > 0
    assert (unweighted / "PhyloAI-RP-GTR.keras").stat().st_size > 0


@pytest.mark.skipif(shutil.which("PolyMoSim") is None, reason="PolyMoSim not installed")
@pytest.mark.parametrize("model", ["JC", "K2P", "F81", "HKY", "GTR"])
def test_nucleotide_benchmark(tmp_path, model):
    if not (paths.models_dir() / "PhyloAI-GTR/saved_model.pb").is_file():
        pytest.skip("Nucleotide network not downloaded")
    pytest.importorskip("tensorflow")
    from phyloai import benchmark

    output = benchmark.run(benchmark.parse_args([
        "--models", str(paths.models_dir()), "--substitution-model", model,
        "--replicates", "1", "--bootstrap-replicates", "2", "--skip-iqtree",
        "--save-features", "--output-root", str(tmp_path),
    ]))
    assert np.load(output / "site_pattern_frequencies.npy").shape == (3, 256)
    assert np.load(output / "bootstrap_site_pattern_frequencies.npy").shape == (6, 256)
    assert "PhyloAI-GTR" in (output / "summary.csv").read_text()
