#include "otf_ionic_solver.h"

#include "otf_controller.h"
#include "otf_features.h"
#include "otf_fit.h"
#include "otf_reference_frame.h"
#include "source_base/constants.h"
#include "source_base/module_parallel/para_mpi_func.h"
#include "source_base/tool_quit.h"
#include "source_esolver/esolver.h"
#include "source_io/module_output/output_log.h"
#include "source_io/module_parameter/md_restart_generation.h"
#include "source_io/module_parameter/parameter.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <stdexcept>
#include <utility>

namespace ModuleMD
{
namespace Otf
{
namespace
{
Parallel::ParaWorld ionic_world()
{
#ifdef __MPI
    return Parallel::ParaWorld::make_mpi("otf", MPI_COMM_WORLD);
#else
    return Parallel::ParaWorld::serial("otf");
#endif
}
void root_call(const Parallel::ParaWorld &world, const std::function<void()> &operation)
{
    std::string error;
    if (world.rank() == 0)
    {
        try
        {
            operation();
        }
        catch (const std::exception &e)
        {
            error = e.what();
        }
    }
    Parallel::bcast_string(error, world);
    if (!error.empty())
    {
        ModuleBase::WARNING_QUIT("md_otf", error);
    }
}

bool needs_stress_labels(const Parameter &p)
{
    return p.mdp.md_otf_require_stress || p.inp.calculation == "cell-relax" ||
           (p.inp.calculation == "md" && p.mdp.md_type == "npt");
}

bool model_has_stress(const std::string &directory)
{
    const std::string db = directory + "training.otf";
    verify_bundle_file(db);
    std::ifstream in(db);
    std::string tag;
    int version;
    int types;
    bool stress;
    std::uint64_t signature;
    if (!(in >> tag >> version >> signature >> types >> stress) || tag != "ABACUS_OTF_DATA" ||
        (version < 1 || version > 4))
    {
        throw std::runtime_error("Invalid OTF model training metadata");
    }
    return stress;
}

class IonicSolver final : public ModuleESolver::ESolver
{
  public:
    IonicSolver(std::unique_ptr<ModuleESolver::ESolver> solver, const Parameter &p, std::ofstream &log)
        : reference_(std::move(solver)), param_(p), log_(log), world_(ionic_world()), frozen_(p.mdp)
    {
    }
    void before_all_runners(BaseCell &base, const Input_para &inp) override
    {
        UnitCell &cell = static_cast<UnitCell &>(base);
        if (reference_)
        {
            reference_->before_all_runners(base, inp);
            controller_.reset(new Controller(cell, *reference_, param_, world_, log_));
            return;
        }
        root_call(
            world_,
            [&]
            {
                verify_bundle_file(frozen_.md_otf_data);
                std::ifstream in(frozen_.md_otf_data);
                std::string tag;
                int format;
                int types;
                if (!(in >> tag >> format) || (tag != "ABACUS_OTF_POSTERIOR" && tag != "ABACUS_OTF_MEAN"))
                {
                    throw std::runtime_error("Invalid OTF frozen model type");
                }
                if (format == 1)
                {
                    frozen_.md_otf_descriptor = "snap";
                    in >> frozen_.md_otf_rcut >> frozen_.md_otf_twojmax;
                    if (!in || !(frozen_.md_otf_rcut > 0) || !std::isfinite(frozen_.md_otf_rcut) ||
                        frozen_.md_otf_twojmax < 1 || frozen_.md_otf_twojmax > 6)
                    {
                        throw std::runtime_error("Invalid OTF frozen SNAP parameters");
                    }
                }
                else
                {
                    std::string descriptor;
                    if (format != 2 || !(in >> descriptor) || descriptor != "density-v1")
                    {
                        throw std::runtime_error("Unknown OTF frozen descriptor");
                    }
                    frozen_.md_otf_descriptor = "density";
                    frozen_.md_otf_twojmax = -1;
                }
                if (!(in >> frozen_.md_otf_basis_limit >> types) || types != cell.ntype ||
                    frozen_.md_otf_basis_limit < (format == 2 ? 1 : 0))
                {
                    throw std::runtime_error("Invalid OTF frozen posterior header");
                }
                if (needs_stress_labels(param_) &&
                    !model_has_stress(frozen_.md_otf_data.substr(0, frozen_.md_otf_data.find_last_of('/') + 1)))
                {
                    throw std::runtime_error(
                        "This deployed OTF model requires stress labels for the requested operation");
                }
                std::vector<std::string> elements;
                for (int i = 0; i < types; ++i)
                {
                    std::string name;
                    if (!(in >> name) || name != cell.atoms[i].label)
                    {
                        throw std::runtime_error("OTF frozen posterior element order mismatch");
                    }
                    elements.push_back(name);
                }
                features_.reset(new Features(elements, frozen_));
                fit_.reset(new Fit(frozen_, features_->columns()));
                mean_only_ = tag == "ABACUS_OTF_MEAN";
                if (mean_only_)
                {
                    fit_->restore_mean(in, types);
                }
                else
                {
                    fit_->restore(in, types, false);
                }
                if ((!mean_only_ && !fit_->available()) || in >> tag)
                {
                    throw std::runtime_error("Incomplete OTF frozen posterior");
                }
            });
    }
    void runner(BaseCell &base, int step) override
    {
        UnitCell &cell = static_cast<UnitCell &>(base);
        if (controller_)
        {
            frame_ = controller_->evaluate_native(step, step, step + 1 == param_.inp.relax_nmax, false);
            conv_esolver = true;
        }
        else
        {
            frame_.resize(1 + 3 * cell.nat + (param_.inp.cal_stress ? 9 : 0));
            root_call(
                world_,
                [&]
                {
                    const Design d = features_->evaluate(cell, param_.inp.cal_stress);
                    const Prediction p = fit_->predict(d);
                    if (!p.valid)
                    {
                        throw std::runtime_error("Invalid frozen OTF prediction");
                    }
                    frame_ = solver_units(p.values, cell.nat, param_);
                    log_ << std::setprecision(15) << " OTF_PREDICT step=" << step + 1 << " calls=0";
                    if (mean_only_)
                    {
                        log_ << " model=svd";
                    }
                    else
                    {
                        log_ << " version=" << fit_->model().version() << " uF=" << p.force_sigma
                             << " uS=" << p.stress_sigma;
                    }
                    log_ << " energy_eV=" << p.values[0] << '\n';
                });
            Parallel::bcast_double(frame_.data(), frame_.size(), world_);
        }
        if (world_.rank() == 0)
        {
            log_ << std::setprecision(15) << " #TOTAL ENERGY# " << cal_energy() * ModuleBase::Ry_to_eV << " eV"
                 << std::endl;
        }
    }
    double cal_energy() override { return frame_.at(0); }
    void cal_force(BaseCell &base, ModuleBase::matrix &force) override
    {
        UnitCell &c = static_cast<UnitCell &>(base);
        force.create(c.nat, 3);
        std::copy_n(frame_.begin() + 1, 3 * c.nat, force.c);
        if (world_.rank() == 0)
        {
            ModuleIO::print_force(log_, c, "TOTAL-FORCE (eV/Angstrom)", force, false);
        }
    }
    void cal_stress(BaseCell &base, ModuleBase::matrix &stress) override
    {
        UnitCell &c = static_cast<UnitCell &>(base);
        stress.create(3, 3);
        std::copy_n(frame_.begin() + 1 + 3 * c.nat, 9, stress.c);
        if (world_.rank() == 0)
        {
            ModuleBase::matrix internal(stress);
            const std::array<double, 3> ext = external_pressure(param_);
            for (int i = 0; i < 3; ++i)
            {
                internal(i, i) += ext[i];
            }
            ModuleIO::print_stress("TOTAL-STRESS", internal, true, false, log_);
        }
    }
    void after_all_runners(BaseCell &base) override
    {
        if (controller_)
        {
            controller_->finish();
        }
        if (reference_ && controller_->has_current_reference())
        {
            reference_->after_all_runners(base);
        }
        else if (reference_)
        {
            reference_->release_runner_resources();
        }
        if (!frame_.empty() && world_.rank() == 0)
        {
            log_ << std::setprecision(15) << " !FINAL_ETOT_IS " << cal_energy() * ModuleBase::Ry_to_eV << " eV"
                 << std::endl;
        }
    }

  private:
    std::unique_ptr<ModuleESolver::ESolver> reference_;
    const Parameter &param_;
    std::ofstream &log_;
    Parallel::ParaWorld world_;
    MD_para frozen_;
    bool mean_only_ = false;
    std::unique_ptr<Controller> controller_;
    std::unique_ptr<Features> features_;
    std::unique_ptr<Fit> fit_;
    std::vector<double> frame_;
};
} // namespace

bool run_offline(const Parameter &p, std::ostream &log)
{
    if (p.mdp.md_otf && p.mdp.md_otf_mode == "run" && p.inp.esolver_type == "snap")
    {
        root_call(
            ionic_world(),
            [&]
            {
                const std::string &coeff = p.mdp.pot_file;
                const std::string dir = coeff.substr(0, coeff.find_last_of('/') + 1);
                // Standalone native SNAP files do not have OTF label provenance.
                if (std::ifstream(dir + "otf.bundle").good())
                {
                    verify_bundle_file(coeff);
                    const std::string expected = dir + "potential.snapparam";
                    verify_bundle_file(expected);
                    if (ModuleIO::MdRestart::file_digest(p.mdp.snap_param_file) !=
                        ModuleIO::MdRestart::file_digest(expected))
                    {
                        throw std::runtime_error(
                            "Use the coefficient and parameter files from the same OTF model bundle");
                    }
                    if (needs_stress_labels(p) && !model_has_stress(dir))
                    {
                        throw std::runtime_error(
                            "This deployed OTF model requires stress labels for the requested operation");
                    }
                }
                else if (needs_stress_labels(p))
                {
                    throw std::runtime_error("OTF stress-label provenance requires an exported model bundle");
                }
            });
    }
    if (!p.mdp.md_otf ||
        (p.mdp.md_otf_mode != "select" && p.mdp.md_otf_mode != "refit" && p.mdp.md_otf_mode != "refitbayesian"))
    {
        return false;
    }
    root_call(ionic_world(), [&] { offline_fit(p.mdp, p.globalv.global_out_dir, log); });
    return true;
}
std::unique_ptr<ModuleESolver::ESolver> ionic_solver(
    std::unique_ptr<ModuleESolver::ESolver> reference, const Parameter &p, std::ofstream &log)
{
    return std::unique_ptr<ModuleESolver::ESolver>(new IonicSolver(std::move(reference), p, log));
}
} // namespace Otf
} // namespace ModuleMD
