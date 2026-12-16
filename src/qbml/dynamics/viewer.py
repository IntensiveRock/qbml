import os
import pickle
import random
import shutil
from pathlib import Path
import hydra
from omegaconf import DictConfig, OmegaConf
import matplotlib.pyplot as plt

import numpy as np

from qbml.dynamics.simulation import simulation


@hydra.main(version_base=None)
def main(cfg: DictConfig):

    # Ensure the user follows the proper procedure.
    assert cfg.title != "pleasechange", "Please change the title by passing: qmlviewer -cn <configname> title=<title_name> and that the config is in the PWD/configs/setgen/ directory!"

    # Unit dictionaries.
    HBAR = {
    "cm-1 fs": 5308.8,
    "cm-1 ps": 5.3088,
    "cm-1 ns": 5.3088e-3,
    "cm-1 us": 5.3088e-6,
    "MHz us" : 0.15915,
    "dimensionless": 1.0,
    }
    k = {"cm-1 K-1": 0.695,
         "MHz K-1" : 2.0835e4,
         "dimensionless" : 1.}
    c = {
        "cm GHz": 30,
        "cm MHz": 3e4,
        "cm THz": 3e7,
        "dimensionless": 1.,
    }
    random.seed(cfg.simulation_parameters.seed)

    # Define the units and constants.
    HBAR = HBAR[cfg.units.hbar]
    SoL = c[cfg.units.speed_of_light]

    # Model parameters.
    ε_in_frequency = cfg.system.epsilon_frequency
    Δ_in_frequency = cfg.system.delta_frequency
    ε = ε_in_frequency #/ SoL  # Convert frequency to wavenumber
    Δ = Δ_in_frequency #/ SoL  # Convert frequency to wavenumber
    qubit_frequency = (Δ ** 2 + ε ** 2) ** 0.5
    SYS_HAMI = np.array([[ε,  Δ],
                         [Δ, -ε]])
    SB_HAMI = np.array(cfg.coupling.sb_operators)
    N_BATHS = len(SB_HAMI)

    # Simulation specific parameters.
    T = cfg.simulation_parameters.temperature
    kT = k[cfg.units.k] * T
    β = 1 / kT  # * k
    # print("The value of β is: ", β)
    ρ_0 = cfg.simulation_parameters.initial_condition
    t_min = cfg.simulation_parameters.t_min
    t_max = cfg.simulation_parameters.t_max
    δt = cfg.simulation_parameters.dt
    times = np.arange(t_min, t_max, δt)

    # Nondimensionalize by qubit frequency and ħ.
    SYS_HAMI = SYS_HAMI / qubit_frequency
    BETA = β * qubit_frequency
    TIMES = times * qubit_frequency / HBAR
    FREQS = np.arange(cfg.simulation_parameters.ω_min,
                      cfg.simulation_parameters.ω_max,
                      cfg.simulation_parameters.dω)

    # Initialize the data storage for simulations.
    tomography = np.zeros((cfg.simulation_parameters.num_sims,
                           len(TIMES),
                           3))
    spectral_densities = np.zeros((cfg.simulation_parameters.num_sims,
                                   len(FREQS),
                                   2))
    spd_params = []
    # Run the simulations.
    for sim in range(cfg.simulation_parameters.num_sims):
        tomo, spds, R_ij = simulation(
            cfg.specden,
            β,
            BETA,
            HBAR,
            qubit_frequency,
            TIMES,
            N_BATHS,
            SYS_HAMI,
            SB_HAMI,
            ρ_0,
        )
        # for i, spd in enumerate(spds):
        #     spectral_densities[sim, :, i] += spd(FREQS)
        tomography[sim] += np.real(tomo)
        pred_fig = plt.figure(layout="constrained", dpi=300, figsize=(4,8))
        colors = {
            'l0' : '#1b3022',
            'l0a' : '#2a443c',
            #'l0' : '#615f8c',
            'l1' : "#61988E",
            'l1a' : '#7261a3',
            'l2' : '#a67db8',
            'l2a' : '#ae89be',
            'slate grey' : '#395756',
            'paynes grey' : '#4f5d75'
}

        gs = pred_fig.add_gridspec(nrows=2, ncols=2)
        dyn_ax = pred_fig.add_subplot(gs[0, :])
        j_x_ax = pred_fig.add_subplot(gs[1, 0])
        j_z_ax = pred_fig.add_subplot(gs[1, 1])
        lw = 1.
        dyn_ax.plot(TIMES, tomo[:,0].real, lw=lw, color=colors['l0'], label=r"$\langle\sigma_x(t)\rangle$")
        dyn_ax.plot(TIMES, tomo[:,1].real, lw=lw, color=colors['l1'], label=r"$\langle\sigma_y(t)\rangle$")
        dyn_ax.plot(TIMES, tomo[:,2].real, lw=lw, color=colors['l2'], label=r"$\langle\sigma_z(t)\rangle$")
        # dyn_ax.set_xlabel(r"Time [$\omega_q^{-1}$]")
        j_x_ax.plot(FREQS, spds[0](FREQS), lw=lw, color="teal")
        j_z_ax.plot(FREQS, spds[1](FREQS), lw=lw, color="purple")
        j_x_ax.set_xlabel(r"Frequency [$\omega_q$]")
        j_z_ax.set_xlabel(r"Frequency [$\omega_q$]")
        j_x_ax.set_ylabel(r"$J_x$")
        j_z_ax.set_ylabel(r"$J_z$")
        dyn_ax.set_xlabel(r"Time [$\omega_q^{-1}$]")
        j_x_ax.set_ylim(bottom=0)
        j_z_ax.set_ylim(bottom=0)
        dyn_ax.legend(loc="upper right", ncol=1, fontsize=14)
        pred_fig.savefig("ray_presentation.png", transparent=True)
        plt.show()
        fig = plt.figure(layout='constrained')
        figgs = fig.add_gridspec(nrows=4, ncols=4)
        for i in range(4):
            for j in range(4):
                tmp_axs = fig.add_subplot(figgs[i,j])
                tmp_axs.plot(TIMES, R_ij[:,i,j].real, color='black', lw=1)
                tmp_axs.plot(TIMES, R_ij[:,i,j].imag, color='red', lw=1)
        plt.show()
        # spd_params.append([vars(spd) for i in spds])


if __name__ == "__main__":
    main()
