"""Random seeds of tf-keras for `phyloai train` (tf-keras <2.19 fails on Python >=3.12 without the fix)."""
import pytest

from phyloai import train

tf_keras = pytest.importorskip("tf_keras")


def test_fixed_seed_functions():
    assert train.fix_tf_keras_seeds(force=True)
    from tf_keras.src import backend
    from tf_keras.src.utils import tf_utils

    tf_keras.utils.set_random_seed(13)
    first = backend.RandomGenerator(None)._create_seed(None)
    assert isinstance(first, int) and isinstance(tf_utils.get_random_seed(), int)
    assert backend.RandomGenerator(None)._create_seed(7) == 7
    tf_keras.utils.set_random_seed(13)
    assert backend.RandomGenerator(None)._create_seed(None) == first  # Still reproducible.

    # The step that failed: building a layer whose initializer has no explicit seed.
    layer = tf_keras.layers.Dense(2)
    layer.build((None, 3))
    assert layer.kernel.shape == (3, 2)


def test_nucleotide_training_options():
    inputs = ["--training-data", "sites.npy", "--topology-data", "labels.npy",
              "--length-data", "lengths.npy", "--substitution-model", "GTR"]
    dna = inputs + ["--method", "nucleotide"]
    args = train.arguments(dna)
    assert (args.architecture, args.length_transform, args.batch_size) == ("gtr", "raw", 64)
    assert args.nucleotide_config["optimizer"] == "nadam"
    for extra in (["--architecture", "b1"], ["--length-transform", "log10"]):
        with pytest.raises(SystemExit):
            train.arguments(dna + extra)
    with pytest.raises(SystemExit):
        train.arguments(inputs + ["--architecture", "gtr"])
