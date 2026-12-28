"""Nucleotide training data from PolyMoSim."""
import shutil

import numpy as np
import pytest

from phyloai import simulate


@pytest.mark.skipif(shutil.which("PolyMoSim") is None, reason="PolyMoSim not installed")
@pytest.mark.parametrize("model", ["JC", "K2P", "F81", "HKY", "GTR"])
def test_dna_simulation(tmp_path, monkeypatch, model):
    monkeypatch.chdir(tmp_path)
    simulate.main(["-sequence_type", "DNA", "-substitution_model", model,
                   "--alignment-length", "100", "--replicates", "1"])
    frequencies, labels, lengths = (np.load(f) for f in simulate.output_filenames(model, None, 100, 1))
    assert frequencies.shape == (6, 256)
    np.testing.assert_allclose(frequencies.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_array_equal(labels.ravel(), [0, 1, 2, 0, 1, 2])
    np.testing.assert_array_equal(lengths, np.full((6, 1), 100))
