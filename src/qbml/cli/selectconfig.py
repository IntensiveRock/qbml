# define the configs as dictionaries that can be exported.

setgen_cfg = {
    "title" : "please change",
    "units" :
    {
        "time" : "dimensionless",
        "energy" : "dimensionless",
        "frequency" : "dimensionless",
        "k" : "dimensionless",
        "hbar" : "dimensionless",
        "speed_of_light" : "dimensionless",
    },
    "simulation_parameters" :
    {
        "seed" : 12345,
        "num_sims" : 1,
        "temperature" : 0.4,
        "t_min" : 0.,
        "t_max" : 10.,
        "dt" : 0.01,
        "ω_min" : 0.,
        "ω_max" : 15.,
        "initial_condition" : [0.5, 0.5, 0.5, 0.5],
    },
    "system": {
        "epsilon_frequency": 5.0,
        "delta": 1.0,
    },
    "coupling": {"sb_operators": [[[0, 1], [1, 0]], [[1, 0], [0, -1]]]},
    "specden":
    {
        "types": ["Lorentzians"],
        "params":
        {
            "x" :
            {
                "centers" : [1., 3.],
                "heights" : [0.5, 2.5],
                "widths" : [0.1,  0.3],
                "scale" : [True, [0.001, 0.007]],
                "n_peaks" : 3,
            },
            "z" :
            {
                "centers" : [1., 3.],
                "heights" : [0.5, 2.5],
                "widths" : [0.1,  0.3],
                "scale" : [True, [0.01, 0.1]],
                "n_peaks" : 3,
            },
        },
    },
}

nn_cfg = {
    "name" : "",
    "cfg_info" : {
        "device" : "cpu",
        "model"  : "",
        "loss_fn": "",
        "optimizer" : "",
    },
    "model_hyperparameters" : {
        "n_encoders" : 1,
        "batch_size" : 10,
        "learning_rate" : 1e-5,
        "weight_decay" : 0,
        "loss_nvp" : 1e-5,
        "epochs" : 100,
        "input_seq_len" : "",
        "target_seq_len" : "",
        "rectifier" : "",
        "block_size" : "",
    },
    "dataset" : {
        "split" : [0.9, 0.1],
    },
    "set_path" : "",
}
