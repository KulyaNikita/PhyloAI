<p align="center">
  <img src="logo.jpg" alt="Logo" width="300"/>
</p>

PhyloAI, an improved version of DeepNNPhylogeny, uses neural networks to reconstruct
phylogenetic trees from protein or nucleotide alignments.

## How does PhyloAI work?

Both workflows use Quartet Pattern Counter (QPC) to calculate site-pattern frequencies
and effective alignment lengths for each quartet. ASTRAL, QFM-FI, or ASTRAQ then
combines the predicted quartet topologies into a species tree.

### Protein workflow

![Protein workflow with ModelDetector and PhyloAI-Fisher](phyloai_workflow.png)

By default, ModelDetector selects a substitution model for each alignment.
The corresponding PhyloAI-Fisher network predicts quartet topologies from 10,000
Fisher-selected site-pattern frequencies and the effective quartet length.
PhyloAI also supports six-state recoded protein models.

### Nucleotide workflow

![Nucleotide workflow with optional PhyloAI-RP filtering before PhyloAI-GTR prediction](phyloai_nucleotide_workflow.png)

PhyloAI-GTR predicts quartet topologies from 256 nucleotide site-pattern frequencies
and the effective quartet length, skipping substitution model selection.
Optional PhyloAI-RP filtering removes quartets predicted to be unreliable before
they reach PhyloAI-GTR.

## Why use PhyloAI?

![Quartet-prediction runtime on one CPU core](quartet_prediction_runtime.png)

PhyloAI is around 263-522 times faster than [DeepNNPhylogeny](https://github.com/cmayer/DeepNNPhylogeny) for the individual quartets predictions. 
IQ-TREE runtime increases strongly with alignment lengths. For the 100,000 long alignments, PhyloAI was approximately 294,000 times faster than IQ-TREE.


## Installation

### With conda (recommended)

PhyloAI and all the programs it uses are on [bioconda](https://bioconda.github.io/).
Use [Miniforge](https://github.com/conda-forge/miniforge) or another conda installation:

```bash
conda create -n phyloai -c conda-forge -c bioconda phyloai
conda activate phyloai
phyloai download-models
phyloai check
```

This installs PhyloAI with [Quartet Pattern Counter (QPC)](https://github.com/cmayer/QuartetPatternCounter),
[ASTRAQ](https://github.com/KulyaNikita/ASTRAQ), [ASTRAL](https://github.com/smirarab/ASTRAL),
[QFM-FI](https://github.com/sharmin-mim/qfm_java), [PolyMoSim](https://github.com/cmayer/PolyMoSim),
Java and TensorFlow. `phyloai check` reports what is installed.

**Intel Macs:** the newest TensorFlow for Intel Macs is 2.18. Its `tf-keras` 2.18
does not work with Python 3.12 or newer, so `phyloai train` fails there (tree reconstruction is not affected). To train networks on an Intel Mac, create the environment with Python 3.11:

```bash
conda create -n phyloai -c conda-forge -c bioconda phyloai python=3.11
```

### Models

By default, `phyloai download-models` downloads and verifies:

- 15 Fisher and three six-state-LA [protein networks](https://www.kaggle.com/models/nikitakulya/phyloai-protein)
  from Kaggle (about 525 MB).
- Three [nucleotide networks](https://www.kaggle.com/models/nikitakulya/phyloai-nucleotide-models)
  from Kaggle (version 1, about 14 MB, CC BY-NC-SA 4.0): PhyloAI-GTR, PhyloAI-RP-GTR and PhyloAI-RP-CW-GTR.
- ModelDetector from Figshare.

Each file is checked against its SHA-256 checksum. The models are stored outside the package in the PhyloAI data folder:

- `~/.local/share/phyloai` on Linux (or `$XDG_DATA_HOME/phyloai`)
- `~/Library/Application Support/phyloai` on macOS
- the folder in the `PHYLOAI_DATA` environment variable, if it is set

The networks are in `models/` and ModelDetector in `ModelDetector.h5`. All conda environments share
the data folder, so the models are downloaded only once. Use `phyloai run --models DIR --detector FILE`
for models elsewhere.

### From the source code (development)

```bash
git clone https://github.com/KulyaNikita/PhyloAI.git
cd PhyloAI
bash install.sh
conda activate phyloAI
```

`install.sh` creates the conda environment `phyloAI` from `environment.yml` (the programs come from
bioconda), installs PhyloAI into it with `pip install -e .` and downloads the models. Use
`--no-models` to skip the download, and `--existing-env` to install into the active environment.
Run the tests with `pytest`.

PhyloAI also installs with pip (`pip install .`), but QPC and the external programs are only available from conda.

### Upgrading from PhyloAI 1.1.1 to 1.2.0

PhyloAI 1.2.0 automatically detects nucleotide alignments and uses PhyloAI-GTR
without model selection. You can filter nucleotide quartets with PhyloAI-RP
before prediction. Both workflows support quartet subsampling, softmax filtering,
progress bars and per-alignment filtering statistics.

You can also simulate nucleotide alignments, train and benchmark nucleotide
topology networks, and train quartet filters with `phyloai train-rp`.

After installing 1.2.0, download the three new nucleotide networks and verify
the installation. PhyloAI reuses previously downloaded models that pass verification.

```bash
phyloai download-models
phyloai check
```

Version 1.2.0 removes the five deprecated Python scripts. Use the corresponding
`phyloai` commands below. If you keep models in the source folder, pass their
paths to `phyloai run` with `--models` and `--detector`. For downloads, replace
the old `--output` option with `phyloai download-models --models DIR`.

## Commands

| Command | Purpose |
|---|---|
| `phyloai run` | Reconstruct a species tree from protein or nucleotide alignments |
| `phyloai download-models` | Download and verify the networks and ModelDetector |
| `phyloai check` | Check the installation: packages, programs and models |
| `phyloai simulate` | Simulate training data with PolyMoSim using a built-in model or `--custom-model FILE` |
| `phyloai train` | Train protein or nucleotide topology networks |
| `phyloai train-rp` | Train a nucleotide quartet reconstructibility predictor |
| `phyloai recode-6state` | Collapse 20-state frequencies into a six-state recoding |
| `phyloai test-datasets` | Simulate protein or nucleotide alignments and evaluate topology networks and IQ-TREE |

`phyloai <command> --help` shows the options of each command.

## Run the workflow

Provide an aligned protein or nucleotide FASTA file containing at least four sequences.
Use `--format` for another supported alignment format.

### Quick start

After installation and `phyloai download-models`, run:

```bash
phyloai run --alignment proteins.fasta --output results
```

This uses ModelDetector, the installed Fisher models, unweighted ASTRAQ, and
one CPU thread. Replace `proteins.fasta` with your alignment; `results` must
be a new output directory. The final tree is saved as `results/astraq.tre`.

### Nucleotide alignments and quartet filtering

PhyloAI detects nucleotide alignments automatically and defaults to PhyloAI-GTR without ModelDetector.
All alignments in a directory must have the same datatype.

```bash
phyloai run --alignment nucleotide.fasta --output results_dna
```

For a custom DNA topology network, use `--models /path/to/network.keras` or point `--models`
to a TensorFlow SavedModel directory. The network must accept 256 site-pattern frequencies
in ACGT order and a separate raw effective length, and return three topology probabilities
(AB|CD, AC|BD, AD|BC). The `--family` option applies only to proteins.

By default, the runner processes all quartets in batches of 1,000. Use `--quartet-proportion 0.05`
to sample 5% before counting patterns. For DNA, use `--rp-model RP-CW` for the
class-weighted model or `--rp-model RP` for the unweighted model. PhyloAI locates
the downloaded network automatically. For a custom model, use `--rp-model PATH`.
Only quartets scoring at least
`--rp-threshold` (default 0.5) proceed to topology prediction. For either datatype, `--softmax-filter`
discards predictions whose highest topology probability falls below the specified value. Both filters are optional.
Taxa absent from all retained quartets are reported in `run_summary.json`.

### Concatenated alignment

```bash
phyloai run \
  --alignment proteins.fasta \
  --method astraq --threads 1 \
  --output results_concatenated
```

### Per-gene alignments

```bash
phyloai run \
  --alignment genes/ \
  --method all --threads 1 \
  --output results_per_gene
```

ModelDetector selects a model for  each alignment independently; predicted quartets are pooled to reconstruct
one final tree per amalgamation method. Taxon identifiers must be consistent across genes.

| `--method` | Amalgamation |
|---|---|
| `astraq` | ASTRAQ, unweighted (default) |
| `astraqw` | ASTRAQw, confidence-weighted |
| `astral` | ASTRAL |
| `qfm` | QFM-FI |
| `all` | All four methods |

To skip ModelDetector and specify a substitution model:

```bash
phyloai run \
  --alignment proteins.fasta --substitution-model LG \
  --method astraqw --threads 1 --output results_LG
```

ModelDetector supports 13 matrices; DCMut and JTTDCMut require explicit
`--substitution-model` selection. The default family is `fisher`.
The runner also supports `--family 6-state-la` and `--family deepnnphylogeny`;
the three 6-state-LA networks are downloaded by `phyloai download-models` into the same model
folder. Original [DeepNNPhylogeny networks](https://zenodo.org/records/7772948) must be provided separately
with `--models /path/to/models`.
Each network must retain its matching metadata and, for Fisher, its selector. Available
6-state-LA models cover Dayhoff, JTT (SR-6), and WAG (KGB-6).

Outputs include final trees (`astraq.tre`, `astraqw.tre`, `astral.tre`, and/or
`qfm.tre`), quartet predictions, logs, `filter_stats.txt` for per-alignment
filter counts, `run_summary.json`, and `running_times.tsv`. Existing output directories
are not overwritten.

```bash
phyloai run --help
```

## Train models

Generate all entries in a training scheme with `phyloai simulate`:

```bash
phyloai simulate \
  -substitution_model LG --training-scheme training_scheme.txt \
  -processes 4 -output_dir simulation_output
```

Alternatively, simulate fixed-length data without a scheme:

```bash
phyloai simulate \
  -substitution_model LG --alignment-length 1000000 --replicates 50000 \
  -processes 4 -output_dir simulation_output_fixed
```

Counts apply per topology and branch regime (three topologies × two regimes).
The supplied scheme generates 1,068,000 examples; the fixed-length example
generates 300,000.  Results are written to disk in bounded
batches (`--batch-size`, default 1,000), producing frequency, label and raw-length
NumPy files. 
See the [simulation details](docs/training-and-benchmarking.md#training-data).

For nucleotide simulations, add `-sequence_type DNA` and select `JC`, `K2P`, `F81`, `HKY` or `GTR`.
For example, `phyloai simulate -sequence_type DNA -substitution_model GTR --alignment-length 500 --replicates 10`
produces 60 rows with 256 frequency columns in `ACGT` Cartesian-product order.

Use `phyloai train` with matching frequency and topology-label arrays.
For proteins, the simulator saves 160,000 frequency columns in `ACDEFGHIKLMNPQRSTVWY`
Cartesian-product order; raw lengths are stored in a separate file.
Fisher, six-state-LA and nucleotide models require this separate file through `--length-data`.
Labels are 0 = AB|CD, 1 = AC|BD, and 2 = AD|BC. Multiple matching files may be
supplied in the same order. Frequency arrays are memory-mapped and read in
batches rather than loaded entirely into RAM.

```bash
phyloai train \
  --training-data simulation_output/site_pattern_frequencies_LG_scheme_training_scheme.npy \
  --topology-data simulation_output/trainTopoClass_LG_scheme_training_scheme.npy \
  --length-data simulation_output/trainLength_LG_scheme_training_scheme.npy \
  --substitution-model LG --method fisher \
  --selected-patterns 10000 --architecture b1 \
  --length-transform log10 \
  --output-dir trained/LG --threads 8
```

This trains a Fisher model with separate pattern and length inputs.
For the DNA simulation above, `--method nucleotide` selects the GTR architecture
with 256 pattern frequencies and a separate raw alignment length:

```bash
phyloai train --method nucleotide --substitution-model GTR \
  --training-data site_pattern_frequencies_GTR_L500_R10.npy \
  --topology-data trainTopoClass_GTR_L500_R10.npy \
  --length-data trainLength_GTR_L500_R10.npy --output-dir trained/GTR
```

Training uses Keras 2: built into TensorFlow 2.15, and the package `tf-keras` (installed with
PhyloAI) for newer TensorFlow versions; `phyloai train` selects it automatically. The trainer
supports three protein families: `--method raw` for fixed-length full-pattern
DeepNNPhylogeny-like networks, `--method fisher` for Fisher, and
`--method six-state --recoding dayhoff-6` (or `sr-6`, `kgb-6`) for six-state-LA.
B1 and B3 architectures (for more details see [DeepNNPhylogeny](https://doi.org/10.1016/j.ympev.2024.108181)) are available for proteins. The length-aware families require
length files; fixed-length raw models do not accept a length input.
It saves the network, metadata, training history, and transformed `.features.npy`
arrays for Fisher and six-state runs. These arrays can be reused with
`--input-format selected --selector-model SELECTOR.npz` or
`--input-format recoded`, respectively; lengths and topology labels remain separate.

See the [training and benchmarking guide](docs/training-and-benchmarking.md)
for simulation details, training-data preparation, and simulated-data benchmarking.

```bash
phyloai train --help
```

### Train a nucleotide reconstructibility predictor

`phyloai train-rp` uses PolyMoSim to simulate quartets and the downloaded PhyloAI-GTR
network to label each resolved quartet prediction as correct or incorrect.

```bash
phyloai train-rp -sequence_type DNA --model GTR --topology all --brlen_mode all \
  --replicates 100 --seqlen 500 --processes 2 --output_dir rp_training
```

Counts apply per topology and branch-length scenario. Star trees are excluded from training.
Use `--training-scheme FILE` in place of `--replicates` and `--seqlen` for multiple lengths.
Class weighting is enabled by default. To train without it using the same data, run

```bash
phyloai train-rp -sequence_type DNA --model GTR --no-class-weights \
  --training-data rp_training/trainFrequency.npy --length-data rp_training/trainLength.npy \
  --correctness-data rp_training/trainCorrectness.npy --output_dir rp_unweighted
```

The examples save `PhyloAI-RP-CW-GTR.keras` with class weighting (default) and
`PhyloAI-RP-GTR.keras` with `--no-class-weights`. Use either file with `phyloai run --rp-model`.

## Credits and citation

When using PhyloAI on protein alignments please cite:
- Kulikov N., Irisarri I., Mayer C., (2026) PhyloAI: Feature Space Complexity Reduction for Amino Acid Quartet Tree Reconstruction and Scalable Phylogenetic Tree Inference. bioRxiv 2026.12.20.775597; https://doi.org/10.64898/2026.12.20.775597

When using a previous generation of models (DeepNNPhylogeny) please cite: [Kulikov et al., 2024](https://doi.org/10.1016/j.ympev.2024.108181).

Please also cite the tools used in your analysis:

- [ModelDetector](https://academic.oup.com/jeb/article/38/1/129/7901717):
  pretrained weights from [Tinh Nguyen's Figshare deposit](https://doi.org/10.6084/m9.figshare.24711765.v22), licensed CC BY 4.0.
- [ASTRAL](https://doi.org/10.1186/s12859-018-2129-y).
- [QFM-FI (Mim et al., 2023)](https://doi.org/10.1093/bioinformatics/btad332).

## Acknowledgements

Dr. Anestis Gkanogiannis restructured PhyloAI 1.1.0 as a Python package with the `phyloai` command,
moved ASTRAQ, QPC, PolyMoSim and QFM-FI into their own bioconda packages, and set up the conda
installation, the model downloads, the tests and GitHub Actions.
