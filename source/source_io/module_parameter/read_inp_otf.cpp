#include "read_input.h"
#include "read_input_tool.h"
#include "source_base/tool_quit.h"

#include <cmath>

namespace ModuleIO
{
void ReadInput::item_md_otf()
{
    {
        Input_Item item("md_otf");
        item.annotation = "Enable on-the-fly Bayesian force-field learning with a KS reference.";
        item.category = "Molecular dynamics";
        item.type = "Boolean";
        item.description = item.annotation;
        item.default_value = "false";
        read_sync_bool(input.mdp.md_otf);
        item.check_value = [](const Input_Item &, const Parameter &para)
        {
            if (!para.mdp.md_otf)
            {
                return;
            }
            const Input_para &in = para.inp;
            const MD_para &md = para.mdp;
            const bool offline =
                md.md_otf_mode == "select" || md.md_otf_mode == "refit" || md.md_otf_mode == "refitbayesian";
            const bool relaxation = in.calculation == "relax" || in.calculation == "cell-relax";
            if (md.md_otf_mode == "run")
            {
                if ((md.md_otf_data.empty() ? in.esolver_type != "snap" : in.esolver_type != "ksdft") ||
                    (in.calculation != "md" && in.calculation != "scf" && !relaxation))
                {
                    ModuleBase::WARNING_QUIT(
                        "md_otf", "Use snap with exported coefficients, or ksdft with md_otf_data pointing to a frozen "
                                  "posterior.");
                }
                return;
            }
            if (offline && (md.md_otf_data.empty() || in.calculation != "scf"))
            {
                ModuleBase::WARNING_QUIT("md_otf", "Offline select/refit needs calculation scf and md_otf_data.");
            }
            if (!offline &&
                (md.md_otf_mode != "train" || (!relaxation && in.calculation != "md") || in.esolver_type != "ksdft" ||
                    (in.basis_type != "pw" && in.basis_type != "lcao") || !in.cal_force ||
                    (!relaxation && ((md.md_type != "nve" && md.md_type != "nvt" && md.md_type != "npt") ||
                                        (md.md_type == "nvt" && md.md_thermostat != "nhc"))) ||
                    ((md.md_otf_require_stress || in.calculation == "cell-relax" ||
                         (!relaxation && md.md_type == "npt")) &&
                        !in.cal_stress) ||
                    in.efield_flag || in.gate_flag || md.plumed || in.socket_driver))
            {
                ModuleBase::WARNING_QUIT(
                    "md_otf", "Requires ground-state PW/LCAO KS MD or relaxation with forces and unbiased labels. NPT, "
                              "cell-relax and md_otf_require_stress require stress.");
            }
            if ((md.md_otf_criterion != "bayes" && md.md_otf_criterion != "spilling") ||
                (md.md_otf_criterion == "spilling" && (md.md_otf_basis_limit == 0 || md.md_otf_adaptive != 0)) ||
                md.md_otf_adaptive < 0 || md.md_otf_adaptive > 2 || md.md_otf_history < 3 ||
                md.md_otf_history > 10000 || md.md_otf_interval < 1 || md.md_otf_test_interval < 0 ||
                md.md_otf_basis_limit < -1 || md.md_otf_basis_min < 2 || md.md_otf_max_frames < 0 ||
                (md.md_otf_basis_limit > 0 && md.md_otf_basis_limit < md.md_otf_basis_min) ||
                (md.md_otf_max_frames && md.md_otf_max_frames < md.md_otf_warmup) ||
                !(md.md_otf_select_tol > 0 && md.md_otf_select_tol < 1) ||
                !(std::isfinite(md.md_otf_local_scale) && md.md_otf_local_scale >= 0) || md.md_otf_scf_retry < 0 ||
                md.md_otf_scf_retry > 1 || !(std::isfinite(md.md_otf_margin) && md.md_otf_margin >= 0) ||
                !(std::isfinite(md.md_otf_slope) && md.md_otf_slope >= 0) ||
                !(std::isfinite(md.md_otf_spread) && md.md_otf_spread >= 0) ||
                (md.md_otf_mode == "select" && md.md_otf_basis_limit == 0))
            {
                ModuleBase::WARNING_QUIT("md_otf", "Invalid OTF sampling, reference-space or history settings.");
            }
            if (!(std::isfinite(md.md_otf_rcut) && md.md_otf_rcut > 0) ||
                !(std::isfinite(md.md_otf_force_tol) && md.md_otf_force_tol >= 0))
            {
                ModuleBase::WARNING_QUIT("md_otf", "Use a finite nonnegative sampling threshold and positive radius.");
            }
            const double scales[] = {md.md_otf_energy_scale, md.md_otf_force_scale, md.md_otf_stress_scale};
            const double weights[] = {md.md_otf_energy_weight, md.md_otf_force_weight, md.md_otf_stress_weight};
            for (int i = 0; i < 3; ++i)
            {
                if (!std::isfinite(scales[i]) || scales[i] < 0)
                {
                    ModuleBase::WARNING_QUIT("md_otf", "Observation scales must be finite and nonnegative.");
                }
                if (!std::isfinite(weights[i]) || weights[i] <= 0 || (scales[i] > 0 && weights[i] != 1))
                {
                    ModuleBase::WARNING_QUIT(
                        "md_otf", "Use a positive relative weight with statistical scaling or "
                                  "unit weight with an explicit physical scale.");
                }
            }
            if (!std::isfinite(md.md_otf_prior) || md.md_otf_prior < 0)
            {
                ModuleBase::WARNING_QUIT("md_otf", "Prior precision must be finite and nonnegative.");
            }
            if (!std::isfinite(md.md_otf_high_factor) || md.md_otf_high_factor <= 1 || md.md_otf_warmup < 1 ||
                md.md_otf_batch < 1 || md.md_otf_twojmax < -1 || md.md_otf_twojmax == 0 || md.md_otf_twojmax > 6)
            {
                ModuleBase::WARNING_QUIT("md_otf", "Invalid threshold multiplier, sample count or twojmax.");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_descriptor");
        item.annotation = "Local descriptor: radial/angular neighbor density or SNAP bispectrum.";
        item.category = "Molecular dynamics";
        item.type = "String";
        item.description = item.annotation;
        item.default_value = "density";
        item.set_availability("md_otf==true");
        read_sync_string(input.mdp.md_otf_descriptor);
        item.reset_value = [](const Input_Item &item, Parameter &para)
        {
            if (!item.is_read() && para.mdp.md_otf_basis_limit == 0)
            {
                para.input.mdp.md_otf_descriptor = "snap";
            }
        };
        item.check_value = [](const Input_Item &, const Parameter &para)
        {
            const MD_para &md = para.mdp;
            if (md.md_otf_descriptor != "density" && md.md_otf_descriptor != "snap")
            {
                ModuleBase::WARNING_QUIT("md_otf_descriptor", "Choose density or snap.");
            }
            if (md.md_otf && md.md_otf_mode != "run" && md.md_otf_descriptor == "density" &&
                (md.md_otf_basis_limit == 0 || md.md_otf_twojmax != -1 || md.md_otf_rcut != 5.0))
            {
                ModuleBase::WARNING_QUIT(
                    "md_otf_descriptor", "Linear SNAP, md_otf_twojmax and md_otf_rcut require md_otf_descriptor snap.");
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_mode");
        item.annotation = "Operation: train, run, select, refit or refitbayesian.";
        item.category = "Molecular dynamics";
        item.type = "String";
        item.description = item.annotation;
        item.default_value = "train";
        item.set_availability("md_otf==true");
        read_sync_string(input.mdp.md_otf_mode);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_data");
        item.annotation = "OTF training database for startup, environment selection or offline refitting.";
        item.category = "Molecular dynamics";
        item.type = "String";
        item.description = item.annotation;
        item.default_value = "";
        item.set_availability("md_otf==true");
        read_sync_string(input.mdp.md_otf_data);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_criterion");
        item.annotation = "Sampling estimator: bayes or spilling.";
        item.category = "Molecular dynamics";
        item.type = "String";
        item.description = item.annotation;
        item.default_value = "bayes";
        item.set_availability("md_otf==true");
        read_sync_string(input.mdp.md_otf_criterion);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_adaptive");
        item.annotation = "Force threshold update: fixed (0), stable post-fit window (1), rolling trend (2).";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "1";
        item.domain.set_rule("value>=0 and value<=2");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_adaptive);
        item.reset_value = [](const Input_Item &item, Parameter &para)
        {
            if (!item.is_read() && para.mdp.md_otf_criterion == "spilling")
            {
                para.input.mdp.md_otf_adaptive = 0;
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_history");
        item.annotation = "History size for adaptive Bayesian force thresholds.";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "10";
        item.domain.set_rule("value>=3");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_history);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_slope");
        item.annotation = "Maximum relative slope for a stable post-fit window.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "0.2";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_slope);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_spread");
        item.annotation = "Maximum relative standard deviation for a stable post-fit window.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "0.4";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_spread);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_margin");
        item.annotation = "Fractional margin added to an updated force threshold.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "0.0";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_margin);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_interval");
        item.annotation = "Minimum ion-step interval between ordinary reference samples.";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "10";
        item.domain.set_rule("value>=1");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_interval);
        item.reset_value = [](const Input_Item &item, Parameter &para)
        {
            if (!item.is_read() && para.mdp.md_otf_mode == "select")
            {
                para.input.mdp.md_otf_interval = 1;
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_random_interval");
        item.annotation = "Draw a reproducible sampling gap from one to md_otf_interval using md_seed.";
        item.category = "Molecular dynamics";
        item.type = "Boolean";
        item.description = item.annotation;
        item.default_value = "false";
        item.set_availability("md_otf==true");
        read_sync_bool(input.mdp.md_otf_random_interval);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_test_interval");
        item.annotation = "Check accepted predictions against DFT at this cadence while retaining ML forces.";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "0";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_test_interval);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_basis_limit");
        item.annotation = "Maximum retained local atomic environments per species (-1 automatic, 0 dense linear SNAP).";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "-1";
        item.domain.set_rule("value>=-1");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_basis_limit);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_basis_min");
        item.annotation = "Minimum retained local environments per species required for kernel fitting.";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "3";
        item.domain.set_rule("value>=2");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_basis_min);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_local_scale");
        item.annotation = "Fraction of the active sampling threshold for admitting a local environment.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "0.6";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_local_scale);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_select_tol");
        item.annotation = "Relative local kernel eigenvalue cutoff for reference sparsification.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "1e-9";
        item.domain.set_rule("value>0 and value<1");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_select_tol);
        item.reset_value = [](const Input_Item &item, Parameter &para)
        {
            if (!item.is_read() && (para.mdp.md_otf_mode == "refit" || para.mdp.md_otf_mode == "refitbayesian"))
            {
                para.input.mdp.md_otf_select_tol = 1e-11;
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_max_frames");
        item.annotation = "Maximum recent labelled frames in a fit (0 uses all archived frames).";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "0";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_max_frames);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_require_stress");
        item.annotation = "Require stress labels also for fixed-cell online training.";
        item.category = "Molecular dynamics";
        item.type = "Boolean";
        item.description = item.annotation;
        item.default_value = "false";
        item.set_availability("md_otf==true");
        read_sync_bool(input.mdp.md_otf_require_stress);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_scf_retry");
        item.annotation = "Number of cold-density retries for a failed reference (0 or 1).";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "0";
        item.domain.set_rule("value>=0 and value<=1");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_scf_retry);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_rcut");
        item.annotation = "SNAP neighborhood radius in Angstrom.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "5.0";
        item.domain.set_rule("value>0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_rcut);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_twojmax");
        item.annotation =
            "Doubled SNAP angular index. Automatic (-1) uses 5 for single-species local kernels and 2 otherwise.";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "-1";
        item.domain.set_rule("value>=-1 and value<=6");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_twojmax);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_force_tol");
        item.annotation = "Initial sampling threshold: per-atom Bayesian force spread in eV/Angstrom, or dimensionless "
                          "spilling (default 0.02).";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "0.002";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_force_tol);
        item.reset_value = [](const Input_Item &item, Parameter &para)
        {
            if (!item.is_read() && para.mdp.md_otf_criterion == "spilling")
            {
                para.input.mdp.md_otf_force_tol = 0.02;
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_high_factor");
        item.annotation = "Uncertainty ratio for immediate refitting.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "2.0";
        item.domain.set_rule("value>1");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_high_factor);
        item.reset_value = [](const Input_Item &item, Parameter &para)
        {
            if (!item.is_read() && para.mdp.md_otf_mode == "select")
            {
                para.input.mdp.md_otf_high_factor = 100.0;
            }
        };
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_warmup");
        item.annotation = "Distinct labelled configurations needed to attempt the first fit.";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "1";
        item.domain.set_rule("value>=1");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_warmup);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_batch");
        item.annotation = "Number of pending labels for an ordinary refit.";
        item.category = "Molecular dynamics";
        item.type = "Integer";
        item.description = item.annotation;
        item.default_value = "5";
        item.domain.set_rule("value>=1");
        item.set_availability("md_otf==true");
        read_sync_int(input.mdp.md_otf_batch);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_prior");
        item.annotation = "Zero jointly estimates coefficient and observation precisions. Positive fixes coefficient "
                          "precision with unit observation precision.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "0";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_prior);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_energy_scale");
        item.annotation = "Energy scale in eV per atom. Zero uses the training-set standard deviation.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "0";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_energy_scale);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_force_scale");
        item.annotation = "Force scale in eV/Angstrom. Zero estimates a standard deviation per Cartesian component.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "0";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_force_scale);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_stress_scale");
        item.annotation = "Stress scale in eV/Angstrom^3. Zero estimates a standard deviation per stress component.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "0";
        item.domain.set_rule("value>=0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_stress_scale);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_energy_weight");
        item.annotation = "Dimensionless relative energy weight for statistical observation scaling.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "1.0";
        item.domain.set_rule("value>0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_energy_weight);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_force_weight");
        item.annotation = "Dimensionless relative force weight for statistical observation scaling.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "1.0";
        item.domain.set_rule("value>0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_force_weight);
        this->add_item(item);
    }
    {
        Input_Item item("md_otf_stress_weight");
        item.annotation = "Dimensionless relative stress weight for statistical observation scaling.";
        item.category = "Molecular dynamics";
        item.type = "Real";
        item.description = item.annotation;
        item.default_value = "1.0";
        item.domain.set_rule("value>0");
        item.set_availability("md_otf==true");
        read_sync_double(input.mdp.md_otf_stress_weight);
        this->add_item(item);
    }
}
} // namespace ModuleIO
