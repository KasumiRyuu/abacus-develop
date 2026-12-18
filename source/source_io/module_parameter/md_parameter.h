#ifndef MD_PARA_H
#define MD_PARA_H

#include <string>
#include <vector>

/**
 * @brief input parameters used in md
 *
 */
struct MD_para
{
    std::string md_otf_descriptor =
        "density";                     ///< Local environment representation for kernel training (density or snap).
    std::string md_otf_mode = "train"; ///< Operation: train, run, select, refit or refitbayesian.
    std::string md_otf_data = ""; ///< OTF training database for startup, environment selection or offline refitting.
    std::string md_otf_criterion = "bayes"; ///< Sampling estimator: bayes or spilling.
    int md_otf_adaptive = 1;    ///< Threshold update: fixed (0), stable post-fit window (1), rolling trend (2).
    int md_otf_history = 10;    ///< History size for adaptive Bayesian force thresholds.
    double md_otf_slope = 0.2;  ///< Maximum relative slope for a stable post-fit window.
    double md_otf_spread = 0.4; ///< Maximum relative standard deviation for a stable post-fit window.
    double md_otf_margin = 0.0; ///< Fractional margin added to an updated force threshold.
    bool md_otf_random_interval = false; ///< Draw a reproducible sampling gap from one to md_otf_interval.
    int md_otf_test_interval = 0;    ///< Check accepted ML nodes against DFT at this cadence (zero disables checking).
    int md_otf_interval = 10;        ///< Minimum ion-step interval between ordinary reference samples.
    int md_otf_basis_limit = -1;     ///< Local references per species: -1 automatic, 0 dense linear SNAP.
    int md_otf_basis_min = 3;        ///< Minimum retained local references per species for kernel fitting.
    double md_otf_local_scale = 0.6; ///< Fraction of the sampling threshold used to select atomic environments.
    double md_otf_select_tol = 1e-9; ///< Relative kernel eigenvalue cutoff for reference selection.
    int md_otf_max_frames = 0;       ///< Maximum recent labelled frames in a fit (0 uses all archived frames).
    bool md_otf_require_stress = false; ///< Require stress labels also for fixed-cell online training.
    int md_otf_scf_retry = 0;           ///< Number of cold-density retries for a failed reference (0 or 1).
    bool md_otf = false;                ///< Enable the online force-field workflow.
    double md_otf_rcut = 5.0;           ///< SNAP neighbor cutoff in angstrom.
    int md_otf_twojmax = -1;            ///< Doubled SNAP angular index (-1 selects the kernel/basis default).
    double md_otf_force_tol = 0.002;    ///< Initial BEE threshold in eV/angstrom, or dimensionless spilling threshold.
    double md_otf_high_factor = 2.0;    ///< Uncertainty ratio that triggers an immediate fit.
    int md_otf_warmup = 1;              ///< Number of distinct reference geometries required to attempt the first fit.
    int md_otf_batch = 5;               ///< Number of pending reference labels that triggers a fit.
    double md_otf_prior = 0.0;          ///< Zero estimates coefficient and observation precisions from evidence.
    double md_otf_energy_scale = 0.0;   ///< Energy scale in eV/atom (zero estimates the training-set deviation).
    double md_otf_force_scale = 0.0;    ///< Force scale in eV/angstrom (zero estimates per-component deviations).
    double md_otf_stress_scale = 0.0;   ///< Stress scale in eV/angstrom^3 (zero estimates per-component deviations).
    double md_otf_energy_weight = 1.0;  ///< Relative weight for statistically scaled energies.
    double md_otf_force_weight = 1.0;   ///< Relative weight for statistically scaled forces.
    double md_otf_stress_weight = 1.0;  ///< Relative weight for statistically scaled stresses.

    int md_nstep = 10;                 ///< md nstep
    bool md_restart = false;           ///< 1: restart MD, 0: no restart MD
    std::string md_type = "nvt";       ///< fire, nve, nvt, npt, langevin, msst
    std::string md_thermostat = "nhc"; ///< specify the thermostat: nhc, anderson, berendsen,
                                       ///< rescaling, rescale_v, csvr
    double md_dt = 1.0;                ///< Time increment (hbar/E_hartree)
    double md_tfirst = -1.0;           ///< Temperature (in Hartree, 1 Hartree ~ 3E5 K)
    double md_tlast = -1.0;            ///< Target temperature
    int out_thermo_freq = 1;           ///< The period to output MD thermodynamic information
    double md_neighbor_skin = 0.0;     ///< Extra neighbor-list radius in Angstrom for MDCell solvers
    int md_restartfreq = 5;            ///< The period to output MD restart information
    int md_seed = -1;                  ///< random seed for MD
    int md_prec_level = 0;             ///< precision level for vc-md

    int lj_rule = 2;                     ///< combination rules used to construct the parameter matrix for LJ potential
    bool lj_eshift = false;              ///< whether to use energy shift for LJ potential
    std::vector<double> lj_rcut = {};    ///< cutoff radius of LJ potential (\AA)
    std::vector<double> lj_epsilon = {}; ///< the value of epsilon for LJ potential (eV)
    std::vector<double> lj_sigma = {};   ///< the value of sigma for LJ potential (\AA)
    std::string pot_file = "graph.pb";   ///< the filename of potential files for CMD such as DP
    std::string snap_param_file = "snap.param"; ///< SNAP parameter file
    double dp_rescaling =
        1.0; ///< rescaling factor for DP model. Energy, force and stress will be multiplied by this factor.
    std::vector<double> dp_fparam =
        {}; ///< The frame parameter for dp potential. The array can be of size :
            ///< dim_fparam. Then all frames are assumed to be provided with the same fparam.
    std::vector<double> dp_aparam =
        {}; ///< The atomic parameter for dp potential. The array can be of size :
            ///< natoms x dim_aparam. Then all frames are assumed to be provided with the same aparam.
            ///< dim_aparam. Then all frames and atoms are assumed to be provided with the same aparam.

    int msst_direction = 2;    ///< shock direction: 0, 1, 2
    double msst_vel = 0.0;     ///< shock msst_vel (\AA/fs)
    double msst_qmass = 1.0;   ///< cell mass-like parameter (mass^2/length^4)
    double msst_vis = 0.0;     ///< artificial msst_vis (mass/length/time)
    double msst_tscale = 0.01; ///< reduction in initial temperature (0~1)

    std::string md_pmode = "iso";    ///< NPT ensemble mode: iso, aniso, tri
    std::string md_pcouple = "none"; ///< whether couple different components:
                                     ///< xyz, xy, yz, xz, none
    double md_tfreq = 0.0;           ///< Oscillation frequency, used to determine qmass
                                     ///< of thermostats coupled with particles
    double md_pfirst = -1.0;         ///< Initial pressure
    double md_plast = -1.0;          ///< Final pressure
    double md_pfreq = 0.0;           ///< Oscillation frequency, used to determine qmass
                                     ///< of thermostats coupled with barostat
    double default_pfreq() const { return 1.0 / 400 / md_dt; }
    int md_tchain = 1; ///< num of thermostats coupled with particles
    int md_pchain = 1; ///< num of thermostats coupled with barostat

    double md_damp = 1.0; ///< Langevin damping parameter (time units)

    double md_csvr_tau = 100.0; ///< CSVR thermostat characteristic time scale (in MD time units)

    double md_tolerance = 100.0; ///< tolerance for velocity rescaling (K)
    int md_nraise = 1;           ///< parameters used when md_type=nvt

    bool plumed = false;                    ///< use PLUMED for collective variables and enhanced
                                            ///< sampling (requires ABACUS compiled with PLUMED)
    std::string plumed_file = "plumed.dat"; ///< input file of PLUMED
};

#endif // MD_PARA_H
