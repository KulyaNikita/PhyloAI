"""Train a nucleotide quartet reconstructibility predictor (phyloai train-rp)."""
import os
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import random
import argparse
from pathlib import Path
from datetime import datetime
import subprocess
import numpy as np
import pickle
from tempfile import TemporaryDirectory
from collections import Counter
from itertools import product
from multiprocessing import get_context
from phyloai.optuna_hparams import nn_topology_configs
from sklearn.model_selection import train_test_split
from phyloai.simulate import parse_length_scheme
from phyloai import paths
from phyloai.benchmark import load_network
from phyloai.train import use_keras2, fix_tf_keras_seeds




brlen_configs = {
    "farris": {
        "br1": (0.1, 0.5),
        "br2": (0.1, 0.5),
        "br3": (0.01, 0.05),
        "br4": (0.001, 0.02),
        "br5": (0.001, 0.02),
        "br6": (0.01, 0.05),
    },
    "felsenstein": {
        "br1": (0.1, 0.5),
        "br2": (0.001, 0.1),
        "br3": (0.1, 0.5),
        "br4": (0.01, 0.05),
        "br5": (0.02, 0.05),
        "br6": (0.01, 0.05),
    },
    "star": {
        "br1": (0.001, 0.5),
        "br2": (0.001, 0.5),
        "br3": (0.0, 0.0),
        "br4": (0.001, 0.5),
        "br5": (0.001, 0.5),
        "br6": (0.0, 0.0),
    },
    "longbr": {
        "br1": (0.1, 0.5),
        "br2": (0.1, 0.5),
        "br3": (0.01, 0.25),
        "br4": (0.1, 0.5),
        "br5": (0.1, 0.5),
        "br6": (0.01, 0.25),
    },
    "extralong": {
        "br1": (0.5, 1.0),
        "br2": (0.5, 1.0),
        "br3": (0.01, 0.25),
        "br4": (0.5, 1.0),
        "br5": (0.5, 1.0),
        "br6": (0.01, 0.25),
    },
    "shortbr": {
        "br1": (0.001, 0.01),
        "br2": (0.001, 0.01),
        "br3": (0.01, 0.25),
        "br4": (0.001, 0.01),
        "br5": (0.001, 0.01),
        "br6": (0.01, 0.25),
    },
    "singlong": {
        "br1": (0.1, 0.5),
        "br2": (0.001, 0.02),
        "br3": (0.01, 0.25),
        "br4": (0.001, 0.02),
        "br5": (0.001, 0.02),
        "br6": (0.01, 0.25),
    },
    "singshort": {
        "br1": (0.001, 0.02),
        "br2": (0.1, 0.5),
        "br3": (0.01, 0.25),
        "br4": (0.1, 0.5),
        "br5": (0.1, 0.5),
        "br6": (0.01, 0.25),
    },
    "shortint": {
        "br1": (0.1, 0.5),
        "br2": (0.1, 0.5),
        "br3": (0.0005, 0.01),
        "br4": (0.1, 0.5),
        "br5": (0.1, 0.5),
        "br6": (0.0005, 0.01),
    },
    "normbr": {
        "br1": (0.1, 0.5),
        "br2": (0.1, 0.5),
        "br3": (0.05, 0.25),
        "br4": (0.1, 0.5),
        "br5": (0.1, 0.5),
        "br6": (0.05, 0.25),
    },
    "intermedbr": {
        "br1": (0.02, 0.5),
        "br2": (0.02, 0.5),
        "br3": (0.01, 0.05),
        "br4": (0.02, 0.5),
        "br5": (0.02, 0.5),
        "br6": (0.01, 0.05),
    },
}


DNA_MODELS = ['JC', 'K2P', 'F81', 'HKY', 'GTR']
AA_MODELS = ['JTT', 'LG', 'WAG_OLD', 'WAG_STAR', 'WAG', 'DAY']


WORKER_MODEL1 = None


def validate_model_sequence_type(model, sequence_type):
    if sequence_type == 'DNA' and model not in DNA_MODELS:
        raise ValueError(f"Invalid DNA model '{model}'. Valid: {DNA_MODELS}")
    elif sequence_type == 'AA' and model not in AA_MODELS:
        raise ValueError(f"Invalid AA model '{model}'. Valid: {AA_MODELS}")

def read_fasta_file(fasta_file):
    sequences = {}
    taxa_names = []
    with open(fasta_file, 'r') as f:
        current_seq = ""
        current_name = None
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_name:
                    sequences[current_name] = current_seq
                current_name = line[1:]
                taxa_names.append(current_name)
                current_seq = ""
            else:
                current_seq += line
        if current_name:
            sequences[current_name] = current_seq
    return sequences, taxa_names

def get_site_pattern_frequencies(alignment_file, normalize=True):
    sequences, taxa_names = read_fasta_file(alignment_file)
    sequences = {name: seq.upper().replace('U', 'T') for name, seq in sequences.items()}
    lengths = {len(seq) for seq in sequences.values()}
    if len(taxa_names) != 4 or len(sequences) != 4 or len(lengths) != 1:
        raise ValueError('Expected an alignment of four distinct taxa')
    patterns = [pattern for pattern in zip(*(sequences[name] for name in taxa_names))
                if all(base in 'ACGT' for base in pattern)]
    total_sites = len(patterns)
    if not total_sites:
        raise ValueError('No valid quartet sites')
    pattern_counts = Counter(patterns)
    all_possible_patterns = list(product('ACGT', repeat=4))
    freq_vector = np.array([pattern_counts[p] for p in all_possible_patterns], dtype=np.float32)
    if normalize:
        freq_vector /= total_sites
    return freq_vector, total_sites, taxa_names


def is_topology_correct(true_topology_id, predicted_topology_id):
    return int(true_topology_id) == int(predicted_topology_id)

def get_branch_lengths(brlen_mode):
    config = brlen_configs[brlen_mode]
    branches = {branch: random.uniform(*limits) for branch, limits in config.items()}
    if brlen_mode == 'felsenstein':
        q = random.uniform(*config['br2'])
        numerator = -18*q + 24*q*q + np.sqrt(243*q - 567*q*q + 648*q**3 - 288*q**4)
        long = float(numerator / (9 - 24*q + 32*q*q)) * random.uniform(1., 1.5)
        branches = dict(zip(config, (long, q, q/2, long, q, q/2)))
    elif brlen_mode != 'star':
        branches['br6'] = branches['br3']
    return branches

def make_tree_file_model(file_name, topology, brlens, seqlen, modelname):
    r1, r2, r3, r4, r5, r6 = [brlens[f"br{i}"] for i in range(1, 7)]
    with open(file_name, "w") as f:
        if topology == 0:
            f.write(f"1.0 {seqlen} {modelname} ((A:{r1},B:{r2}):{r3},(C:{r4},D:{r5}):{r6})\n")
        elif topology == 1:
            f.write(f"1.0 {seqlen} {modelname} ((A:{r1},C:{r2}):{r3},(B:{r4},D:{r5}):{r6})\n")
        elif topology == 2:
            f.write(f"1.0 {seqlen} {modelname} ((A:{r1},D:{r2}):{r3},(C:{r4},B:{r5}):{r6})\n")


def make_model_file(file_name, model, alpha, pinv, tstv, bf1, bf2,
                    ac, ag, at, cg, ct, gt, modelname):
    with open(file_name, "w") as f:
        f.write(f"begin model\nname: {modelname}\nmodeltype: {model}\nshape: {alpha}\npinv: {pinv}\n")
        if model in ["K2P", "HKY"]: f.write(f"tstv: {tstv}\n")
        if model in ["F81", "HKY", "GTR"]: f.write(f"basefreq: {bf1} {bf2} {bf1} {bf2}\n")
        if model == "GTR": f.write(f"rrates: {ac} {ag} {at} {cg} {ct} {gt}\n")
        f.write("end model\n")

def run_model1_prediction(alignment_file, ml_model_path):
    global WORKER_MODEL1
    if WORKER_MODEL1 is None:
        WORKER_MODEL1 = load_network(ml_model_path)
    freq_vector, length, _ = get_site_pattern_frequencies(alignment_file, normalize=True)
    predictions = WORKER_MODEL1.predict([freq_vector[None, :], np.array([[length]], dtype=np.float32)], verbose=0)
    return int(np.argmax(predictions[0]))

def store_minimal_training_data(freq_vector, length, is_correct, replicate_id, output_dir):
    data = {
        'frequency_array': freq_vector,
        'length': length,
        'metadata': {
            'performance_metrics': {
                'is_correct_topology': None if is_correct is None else int(is_correct)
            }
        }
    }
    filename = Path(output_dir) / f"rep{replicate_id}_data.pkl"
    with open(filename, 'wb') as f:
        pickle.dump(data, f)

def process_sample_with_pipeline(alignment_file, ml_model_path, topology_id, replicate_id, output_dir):
    predicted_topology = run_model1_prediction(alignment_file, ml_model_path)
    freq_vector, length, _ = get_site_pattern_frequencies(alignment_file, normalize=True)
    correct = None if topology_id is None else is_topology_correct(topology_id, predicted_topology)
    store_minimal_training_data(freq_vector, length, correct, replicate_id, output_dir)
    print(f"   Topology predicted: {predicted_topology} | Correct: {correct}")
    return correct

def simulate_and_process_sample(rep, model, seqlen, topology, brlen_mode, sequence_type, output_dir,
                                ml_model_path=None):
    random.seed(13 + rep)
    runID = f"{model}_rep{rep}_{random.randint(1000,9999)}"
    modelname = model + "_model"
    print(f"\n{'='*50}\nProcessing Replicate {rep + 1}: {runID}\n{'='*50}")
    validate_model_sequence_type(model, sequence_type)
    shape = round(random.uniform(0.01, 4.0), 3)
    pinv = round(random.uniform(0.0, 0.5), 3)
    tstv = round(random.uniform(1.0, 2.0), 3)
    bf1 = round(random.uniform(0.2, 0.3), 3)
    bf2 = round((1.0 - 2 * bf1) / 2, 3)
    ac = round(random.uniform(0.1, 1.0), 3)
    ag = round(random.uniform(0.1, 1.0), 3)
    at = round(random.uniform(0.1, 1.0), 3)
    cg = round(random.uniform(0.1, 1.0), 3)
    ct = round(random.uniform(0.1, 1.0), 3)
    gt = round(random.uniform(0.1, 1.0), 3)
    brlens = get_branch_lengths(brlen_mode)
    with TemporaryDirectory(prefix=f"quartet_{runID}_", dir=output_dir) as temporary:
        workdir = Path(temporary)
        model_file = workdir / f"model_{runID}.txt"
        tree_file = workdir / f"tree_{runID}.txt"
        output_file = workdir / f"simulated_alignment_{runID}.fas"
        make_model_file(model_file, model, shape, pinv, tstv, bf1, bf2, ac, ag, at, cg, ct, gt, modelname)
        make_tree_file_model(tree_file, topology, brlens, seqlen, modelname)
        with open(output_file, 'w') as output:
            subprocess.run(["PolyMoSim", "-s", str(random.randint(1, 999999)), "-m", str(model_file),
                        "-t", str(tree_file), "-f", "fasta", "-n", "1"],
                        stdout=output, check=True)
        return process_sample_with_pipeline(output_file, ml_model_path, None if brlen_mode == "star" else topology, rep, output_dir / "congruence_data")

def get_optimizer(name):
    optimizer = tf.keras.optimizers.get(name)
    optimizer.learning_rate.assign(nn_topology_configs['PhyloAI-GTR']['learning_rate'])
    return optimizer


def model_2(input_dim, hparam):
    freq_input = tf.keras.layers.Input(shape=(input_dim,), name='freq_input')
    length_input = tf.keras.layers.Input(shape=(1,), name='length_input')
    pattern_norm = tf.keras.layers.Normalization(name='normalize_patterns')
    length_norm = tf.keras.layers.Normalization(name='normalize_length_raw')

    def branch(x, config):
        for layer in config['layer_params']:
            x = tf.keras.layers.Dense(layer['n_units'], activation=layer['activation'])(x)
            if 'dropout' in layer:
                x = tf.keras.layers.Dropout(layer['dropout'])(x)
        return x

    site = branch(pattern_norm(freq_input), hparam['site_patt_branch'])
    length = branch(length_norm(length_input), hparam['length_branch'])
    merged = tf.keras.layers.Concatenate()([site, length])
    merged = branch(merged, hparam['main_network'])
    output = tf.keras.layers.Dense(1, activation='sigmoid')(merged)
    ann = tf.keras.Model([freq_input, length_input], output, name='PhyloAI_RP')
    ann.compile(optimizer=get_optimizer(hparam['optimizer']),
                loss='binary_crossentropy', metrics=['accuracy'])
    return ann


def train_model2(model2, data_dir, model_name, batch_size=64, epochs=50, patience=20, training_files=None, use_class_weights=True):
    X_freq, X_length, y = [], [], []
    pkl_files = [] if training_files else sorted(Path(data_dir).glob("*.pkl"))
    for pkl_file in pkl_files:
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
        is_correct = data['metadata']['performance_metrics']['is_correct_topology']
        if is_correct is None:  # Star trees have no unique resolved topology.
            continue
        X_freq.append(data['frequency_array'])
        X_length.append([data['length']])
        y.append(is_correct)
    if training_files:
        X_freq, X_length, y = [np.load(path) for path in training_files]
    X_freq = np.asarray(X_freq, dtype=np.float32)
    X_length = np.asarray(X_length, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if X_length.ndim == 1:
        X_length = X_length.reshape(-1, 1)
    if X_freq.shape != (len(y), 256) or X_length.shape != (len(y), 1):
        raise ValueError('Expected matching (N,256) frequencies, (N,1) lengths, and N correctness labels')
    if (not np.isfinite(X_freq).all() or not np.isfinite(X_length).all()
            or np.any(X_length <= 0) or not np.isin(y, [0, 1]).all()):
        raise ValueError('Features must be finite, lengths positive, and correctness labels binary')
    if len(y) < 5 or len(set(y)) != 2:
        raise ValueError('PhyloAI-RP training needs at least five samples and both correctness classes')
    output_dir = Path(data_dir).parent
    np.save(output_dir / 'trainFrequency.npy', X_freq)
    np.save(output_dir / 'trainLength.npy', X_length)
    np.save(output_dir / 'trainCorrectness.npy', y)
    # All records, including excluded stars, are now no longer needed.
    for pkl_file in pkl_files:
        pkl_file.unlink()
    train, validation = train_test_split(np.arange(len(y)), test_size=0.2, random_state=13)
    counts = np.bincount(y[train].astype(int), minlength=2)
    if np.any(counts == 0):
        raise ValueError('Both correctness classes must be present in the training split')
    class_weights = {i: len(train) / (2 * int(counts[i])) for i in range(2)} if use_class_weights else None
    print(f'Class weights: {class_weights}' if use_class_weights else 'Class weighting disabled')
    model2.get_layer('normalize_patterns').adapt(X_freq[train])
    model2.get_layer('normalize_length_raw').adapt(X_length[train])
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=patience, min_delta=1e-4,
        restore_best_weights=True, verbose=1,
    )
    model2.fit([X_freq[train], X_length[train]], y[train], epochs=epochs, batch_size=batch_size,
               validation_data=([X_freq[validation], X_length[validation]], y[validation]),
               class_weight=class_weights, callbacks=[early_stopping], shuffle=True)
    prefix = "PhyloAI-RP-CW" if use_class_weights else "PhyloAI-RP"
    model2.save(output_dir / f"{prefix}-{model_name}.keras")
    print(" PhyloAI-RP trained and saved.")



def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("-sequence_type", type=str, choices=["DNA"], required=True)
    parser.add_argument("--replicates", type=int, help="Fixed-length replicate count (default: 1)")
    parser.add_argument("--seqlen", type=int, help="Fixed alignment length (default: 1000)")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--topology", choices=["0", "1", "2", "all"], default="0")
    parser.add_argument("--brlen_mode", choices=[*brlen_configs, "all"])
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--ml_model_path", type=Path, help="Topology network (default: downloaded PhyloAI-GTR)")
    parser.add_argument("--training-data", type=Path, help="Saved (N,256) pattern-frequency .npy array")
    parser.add_argument("--correctness-data", type=Path, help="Matching binary correctness-label .npy array")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--training-scheme", type=Path,
                        help="Text file of <length> <replicates> rows, applied per topology/scenario")
    source.add_argument("--length-data", type=Path,
                        help="Raw .npy lengths: one per training row with --training-data, otherwise one per replicate")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--no-class-weights", action="store_true", help="Disable automatic class weighting")
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args(argv)
    if args.training_data:
        if not args.length_data or not args.correctness_data:
            parser.error('--training-data requires --length-data and --correctness-data')
        if args.replicates is not None or args.seqlen is not None or args.brlen_mode or args.ml_model_path:
            parser.error('Omit simulation options when supplying --training-data')
    elif args.correctness_data or not args.brlen_mode:
        parser.error('Simulation requires --brlen_mode; correctness labels require --training-data')
    else:
        args.ml_model_path = args.ml_model_path or paths.models_dir() / 'PhyloAI-GTR'
        if not args.ml_model_path.exists():
            parser.error('Topology network missing. Run phyloai download-models or provide --ml_model_path')
    if min(args.epochs, args.patience, args.processes) < 1:
        parser.error('Epochs, patience, and processes must be positive')
    if args.training_scheme and (args.replicates is not None or args.seqlen is not None):
        parser.error('--training-scheme provides lengths and counts; omit --replicates and --seqlen')
    args.replicates = 1 if args.replicates is None else args.replicates
    args.seqlen = 1000 if args.seqlen is None else args.seqlen
    validate_model_sequence_type(args.model, args.sequence_type)
    global tf
    use_keras2()
    if os.environ.get("TF_USE_LEGACY_KERAS") == "1":
        fix_tf_keras_seeds()
    import tensorflow as tf
    tf.keras.utils.set_random_seed(13)
    output_dir = Path(args.output_dir) if args.output_dir else Path(f"pipeline_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    output_dir.mkdir(parents=True, exist_ok=False)
    congruence_dir = output_dir / "congruence_data"
    if args.training_data:
        print('Training PhyloAI-RP from provided arrays...', flush=True)
        hparams = nn_topology_configs['PhyloAI-GTR']
        train_model2(model_2(256, hparams), congruence_dir, args.model,
                     batch_size=hparams['batch_size'], epochs=args.epochs, patience=args.patience,
                     training_files=(args.training_data, args.length_data, args.correctness_data),
                     use_class_weights=not args.no_class_weights)
        return
    congruence_dir.mkdir(exist_ok=True)
    topologies = [0, 1, 2] if args.topology == "all" else [int(args.topology)]
    brlen_modes = list(brlen_configs.keys()) if args.brlen_mode == "all" else [args.brlen_mode]
    if min(args.replicates, args.seqlen, args.epochs, args.processes, args.patience) < 1:
        parser.error('Replicates, length, epochs, processes, and patience must be positive')
    lengths = np.full(args.replicates, args.seqlen)
    if args.training_scheme:
        scheme = parse_length_scheme(args.training_scheme)
        lengths = np.repeat([length for length, _ in scheme], [reps for _, reps in scheme])
    elif args.length_data:
        lengths = np.load(args.length_data).reshape(-1)
        if (len(lengths) != args.replicates or not np.isfinite(lengths).all()
                or np.any(lengths < 1) or np.any(lengths != np.floor(lengths))):
            parser.error('--length-data must contain one positive integer length per replicate')
    rep_index = 0


    tasks = []
    for topo in topologies:
        for brmode in brlen_modes:
            for length in lengths:
                tasks.append((rep_index, args.model, int(length), topo, brmode, args.sequence_type, output_dir, args.ml_model_path))
                rep_index += 1


    max_procs = min(args.processes, os.cpu_count() or 1)
    with get_context('spawn').Pool(processes=max_procs) as pool:
        pool.starmap(simulate_and_process_sample, tasks)
    print("\nTraining PhyloAI-RP")
    hparams = nn_topology_configs['PhyloAI-GTR']
    model2_instance = model_2(256, hparams)
    train_model2(model2_instance, data_dir=congruence_dir, model_name=args.model, batch_size=hparams['batch_size'], epochs=args.epochs, patience=args.patience, use_class_weights=not args.no_class_weights)
    print("PhyloAI-RP training complete.")

if __name__ == "__main__":
    main()
