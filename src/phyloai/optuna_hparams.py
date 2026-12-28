nn_topology_configs = {
    "PhyloAI-GTR": {
        "site_patt_branch": {
            "n_layers": 3,
            "layer_params": [
                {
                    "n_units": 448,
                    "activation": "relu",
                    "dropout": 0.20232106516279094,
                },
                {
                    "n_units": 320,
                    "activation": "sigmoid",
                    "dropout": 0.4835373435637664,
                },
                {
                    "n_units": 224,
                    "activation": "sigmoid",
                    "dropout": 0.22030098942960696,
                },
            ],
        },
        "length_branch": {
            "n_layers": 0,
            "layer_params": [],
        },
        "main_network": {
            "n_layers": 1,
            "layer_params": [
                {
                    "n_units": 224,
                    "activation": "tanh",
                    "dropout": 0.47370224884628775,
                },
            ],
        },
        "optimizer": "nadam",
        "learning_rate": 2.5618102559835107e-05,
        "batch_size": 64,
    }
}
