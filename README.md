# QBML

## Quick Start

All of the commands available to you at the command line can be found by running:

```bash

qbml --help

```

## Guide

### 1. Deploy the project structure

QBML relies on a specific file structure when looking for configuration files, training data, models, etc. In order to deploy this structure, navigate to a directory you would like to create the project in and run,

```bash

qbml deploy -n <project-name> -loc <path-(default=.)>

```

You should now have a directory with the following structure:

```

project
|-- committees    # committees are stored here after training
|   configs
|   |-- setgen    # training set generation configuration files
|   |-- training  # model training parameter configuration files
|-- data          # simulation data is stored here
|-- logs          # set generation and training logs are stored here
|-- models        # trained models are stored here

```

### 2. Configuration files

While you can use the tools in this package for scripts, we provide a set a prebuilt scripts to run Redfield dynamics of generalized spin boson model. The user can change the values of the configuration file to change different system and bath Hamiltonian parameters. The units for dimensionless simulation are ħ=1 and non-dimensionalized by the qubit frequency. An example configuration file is found in the examples section of this repository. You can save this form in the configs/setgen directory of your project and edit it as you desire. 

NOTE: The parameters provided in this document are great, but feel free to tinker.

### 3. Running the simulations | Viewing and Saving

Running generalized spin boson simulations is facilitated by two command line tools:

1. qbml tomo   - Generate datasets from the provided configuration file
2. qbml tomop  - Visualize a configuration file. Does not save data

It is recommended to visualize the configuration before committing to saving.

#### Example usage

```bash

qbml tomo -c <path-to-configuration>

qbml tomop <name-of-set> -c <path-to-configuration>

```
