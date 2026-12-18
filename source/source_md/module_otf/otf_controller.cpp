#include "otf_controller.h"

#include "otf_features.h"
#include "otf_fit.h"
#include "otf_model.h"
#include "otf_reference_frame.h"
#include "otf_sampling.h"
#include "source_base/module_parallel/para_mpi_func.h"
#include "source_base/tool_quit.h"
#include "source_cell/mdcell.h"
#include "source_esolver/esolver.h"
#include "source_io/module_parameter/parameter.h"
#include "source_md/run_md.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ModuleMD
{
namespace Otf
{
namespace
{
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }
} // namespace

Controller::Controller(
    MDCell &cell,
    ModuleESolver::ESolver &solver,
    const Parameter &p,
    const Parallel::ParaWorld &world,
    std::ostream &log)
    : Controller(cell.backing_unitcell(), solver, p, world, log)
{
    mdcell_ = &cell;
}

Controller::Controller(
    UnitCell &cell,
    ModuleESolver::ESolver &solver,
    const Parameter &p,
    const Parallel::ParaWorld &world,
    std::ostream &log)
    : cell_(cell), solver_(solver), param_(p), world_(world), log_(log), db_(new Database),
      sampling_(new Sampling(p.mdp.md_otf_force_tol))
{
    on_root(
        [&]
        {
            for (int t = 0; t < cell.ntype; ++t)
            {
                db_->elements.push_back(cell.atoms[t].label);
                db_->counts.push_back(cell.atoms[t].na);
            }
            db_->stress = p.inp.cal_stress;
            db_->signature = electronic_signature(p, cell);
            db_->labels.set_species(db_->counts);
            features_.reset(new Features(db_->elements, p.mdp));
            fit_.reset(new Fit(p.mdp, features_->columns()));
            if (!p.mdp.md_restart)
            {
                fit_->initialize_limit(db_->counts);
            }
            fingerprint_ = fingerprint(p, cell);
            recovery_id_ = recovery_fingerprint(p, cell);
            if (!p.mdp.md_restart && !p.mdp.md_otf_data.empty())
            {
                Database source = load_database(p.mdp.md_otf_data);
                if (source.signature != db_->signature || source.elements != db_->elements ||
                    source.counts != db_->counts || source.stress != db_->stress)
                {
                    throw std::runtime_error("OTF seed database reference settings, composition or stress mismatch");
                }
                seed_count_ = source.labels.size();
                int seed = -seed_count_;
                for (Label record : source.labels.records())
                {
                    record.step = seed++;
                    db_->labels.add(std::move(record));
                }
                fit_->seed_dictionary(source);
                fit_->refit(*features_, *db_);
            }
            if (!p.mdp.md_restart)
            {
                run_ = new_trajectory(p.globalv.global_out_dir);
            }
            log_ << " OTF enabled: " << (p.mdp.md_otf_basis_limit ? "local kernel" : "linear SNAP")
                 << " descriptor=" << p.mdp.md_otf_descriptor << " descriptor_columns=" << features_->columns()
                 << " input_digest=" << fingerprint_ << '\n';
        });
}

Controller::Controller(Controller &&other) = default;
Controller::~Controller() = default;

void Controller::broadcast(std::vector<double> &frame) const
{
    int size = static_cast<int>(frame.size());
    Parallel::bcast_int(size, world_);
    frame.resize(size);
    if (size > 0)
    {
        Parallel::bcast_double(frame.data(), size, world_);
    }
}

void Controller::on_root(const std::function<void()> &task) const
{
    std::string failure;
    if (world_.rank() == 0)
    {
        try
        {
            task();
        }
        catch (const std::exception &e)
        {
            failure = e.what();
        }
    }
    Parallel::bcast_string(failure, world_);
    if (!failure.empty())
    {
        ModuleBase::WARNING_QUIT("md_otf", failure);
    }
}

void Controller::evaluate(
    int local,
    int step,
    bool moved,
    double &energy,
    ModuleBase::matrix &stress)
{
    const Clock::time_point start = Clock::now();
    mdcell_->sync_backing_unitcell(moved);
    last_gather_seconds_ = elapsed(start);
    const bool last = Run_MD::is_last_step(step, param_.mdp.md_nstep);
    const bool replay = local == 0 && param_.mdp.md_restart;
    evaluate_native(local, step, last, replay);
    publish(*mdcell_, last_native_, param_.inp.cal_stress, energy, stress);
}

std::vector<double> Controller::evaluate_reference(int local, int step)
{
    UnitCell &c = cell_;
    const MD_para &md = param_.mdp;
    const bool want_stress = param_.inp.cal_stress;
    std::vector<double> native;
    // The KS participants see identical geometry and branch, including
    // the first real electronic call (local step zero) after a restart.
    const ModuleBase::Matrix3 &h = c.latvec;
    const std::vector<double> lattice = {c.lat0, h.e11, h.e12, h.e13, h.e21, h.e22, h.e23, h.e31, h.e32, h.e33};
    if (!reference_lattice_.empty() && step > last_dft_ + 1)
    {
        solver_.reset_after_ml_gap();
        c.ionic_position_updated = true;
        if (lattice != reference_lattice_)
        {
            c.cell_parameter_updated = true;
        }
    }
    for (int attempt = 0;; ++attempt)
    {
        ++calls_;
        try
        {
            const int solver_step = reference_lattice_.empty() ? 0 : local;
            native = reference(solver_, c, world_, solver_step, want_stress);
            break;
        }
        catch (const std::exception &e)
        {
            ++sampling_->failures;
            if (world_.rank() == 0)
            {
                log_ << " OTF_REFERENCE_REJECT step=" << step + 1 << " attempt=" << attempt + 1 << " calls=" << calls_
                     << " failures=" << sampling_->failures << " archived=0 reason=" << e.what() << std::endl;
            }
            if (attempt >= md.md_otf_scf_retry)
            {
                ModuleBase::WARNING_QUIT("md_otf reference", e.what());
            }
            solver_.reset_after_ml_gap();
            c.ionic_position_updated = true;
        }
    }
    reference_lattice_ = lattice;
    last_dft_ = step;
    return native;
}

const std::vector<double> &Controller::evaluate_native(
    int local,
    int step,
    bool final_node,
    bool replay)
{
    UnitCell &c = cell_;
    const MD_para &md = param_.mdp;
    const bool want_stress = param_.inp.cal_stress;
    double spill = -1;
    double previous_threshold = 0;
    double previous_prior = 0;
    double previous_noise = 0;
    std::unique_ptr<Design> design;
    Prediction pred;
    Decision decision{Action::label, "warmup", -1};
    int use_dft = 1;
    int old_version = 0;
    bool model_available = false;
    double feature_sec = 0;
    double prediction_sec = 0;
    double fit_sec = 0;
    double reference_sec = 0;
    std::vector<double> g;
    on_root(
        [&]
        {
            g = geometry(c);
            if (replay)
            {
                restore(step, g);
                use_dft = 0;
                return;
            }
            const Clock::time_point start = Clock::now();
            design.reset(new Design(features_->evaluate(c, want_stress)));
            feature_sec = elapsed(start);
            old_version = fit_->model().version();
            model_available = fit_->available();
            previous_prior = fit_->model().fitted_prior();
            previous_noise = fit_->model().fitted_noise();
            const Clock::time_point prediction_start = Clock::now();
            if (model_available)
            {
                pred = fit_->predict(*design);
            }
            prediction_sec = elapsed(prediction_start);
            previous_threshold = sampling_->force_threshold;
            if (md.md_otf_criterion == "spilling")
            {
                spill = fit_->spilling(*design);
            }
            decision = sampling_->decide_step(md, pred, spill, model_available, final_node, step);
            use_dft = decision.action != Action::predict;
        });
    const Clock::time_point decision_start = Clock::now();
    Parallel::bcast_int(use_dft, world_);
    const double decision_seconds = elapsed(decision_start);
    std::vector<double> native;
    if (use_dft)
    {
        const Clock::time_point start = Clock::now();
        native = evaluate_reference(local, step);
        reference_sec = elapsed(start);
    }
    on_root(
        [&]
        {
            if (replay)
            {
                log_ << " OTF_REPLAY step=" << step + 1 << " source=" << (last_ml_ ? "ML" : "DFT")
                     << " version=" << fit_->model().version() << " calls=" << calls_
                     << " samples=" << db_->labels.size() << '\n';
                return;
            }
            std::vector<double> residual(3, -1.0);
            int label_id = -1;
            double update_delta = 0.0;
            double atom_force_error = -1;
            const Clock::time_point update_start = Clock::now();
            if (use_dft)
            {
                ++dft_nodes_;
                const std::vector<double> y = training_units(native, c.nat, param_);
                if (!finite_values(y))
                {
                    throw std::runtime_error("Non-finite converted DFT label");
                }
                const bool unseen = !db_->labels.contains(g);
                if (pred.valid)
                {
                    residual.assign(3, 0.0);
                    residual[0] = std::abs(y[0] - pred.values[0]) / c.nat;
                    for (int i = 1; i <= 3 * c.nat; ++i)
                    {
                        residual[1] = std::max(residual[1], std::abs(y[i] - pred.values[i]));
                    }
                    atom_force_error = 0;
                    for (int i = 1; i <= 3 * c.nat; i += 3)
                    {
                        const double xy = std::hypot(y[i] - pred.values[i], y[i + 1] - pred.values[i + 1]);
                        atom_force_error = std::max(atom_force_error, std::hypot(xy, y[i + 2] - pred.values[i + 2]));
                    }
                    for (std::size_t i = 1 + 3 * c.nat; i < y.size(); ++i)
                    {
                        residual[2] = std::max(residual[2], std::abs(y[i] - pred.values[i]));
                    }
                }
                if (decision.action != Action::check && unseen)
                {
                    Label s;
                    s.step = step;
                    s.geometry = g;
                    s.values = y;
                    archive_label(param_.globalv.global_out_dir, run_, fingerprint_, s);
                    fit_->observe(*design, y, pred, previous_threshold);
                    db_->labels.add(std::move(s));
                    label_id = step;
                }
                if (decision.action == Action::check)
                {
                    native = solver_units(pred.values, c.nat, param_);
                }
            }
            else
            {
                native = solver_units(pred.values, c.nat, param_);
            }
            // Flush any pending labels at the endpoint after choosing this node's physical frame.
            const bool fit_due = final_node || !model_available || decision.action == Action::refit ||
                                 fit_->model().pending() >= md.md_otf_batch;
            if (fit_due && fit_->model().pending() && db_->labels.size() >= md.md_otf_warmup)
            {
                fit_->commit(*features_, *db_, *design);
                if (fit_->model().version() == old_version)
                {
                    log_ << " OTF_FIT_DEFERRED step=" << step + 1 << " reason=" << fit_->deferred_reason()
                         << " minimum_references_per_species=" << md.md_otf_basis_min
                         << " samples=" << db_->labels.size() << '\n';
                }
            }
            const bool fitted = fit_->available() && fit_->model().version() != old_version;
            double after_fit = 0;
            if (fitted && (md.md_otf_adaptive || pred.valid))
            {
                const Prediction updated = fit_->predict(*design);
                after_fit = updated.force_sigma;
                if (pred.valid)
                {
                    update_delta = (updated.values[0] - pred.values[0]) / c.nat;
                }
            }
            fit_sec = elapsed(update_start);
            sampling_->accept(md, decision, pred, step, use_dft && decision.action != Action::check, fitted, after_fit);
            if (fitted || (final_node && fit_->available() && fit_->model().version() != published_version_))
            {
                const std::string bundle = fit_->publish(param_.globalv.global_out_dir, *features_, *db_, true);
                published_version_ = fit_->model().version();
                log_ << " OTF_MODEL version=" << published_version_ << " directory=" << bundle << '\n';
            }
            last_native_ = std::move(native);
            last_geometry_ = std::move(g);
            last_ml_ = !use_dft || decision.action == Action::check;
            ++nodes_;
            std::ostringstream row;
            row << std::setprecision(9) << " OTF_NODE step=" << step + 1 << " local=" << local + 1
                << " source=" << (last_ml_ ? "ML" : "DFT") << " scf=" << (use_dft ? "converged" : "skipped")
                << " reason=" << decision.reason << " uF=" << (pred.valid ? pred.force_sigma : -1)
                << " uS=" << (pred.valid && want_stress ? pred.stress_sigma : -1) << " ratio=" << decision.ratio
                << " label=" << (label_id < 0 ? label_id : label_id + 1) << " samples=" << db_->labels.size()
                << " pending=" << fit_->model().pending() << " version_before=" << old_version
                << " version=" << fit_->model().version() << " model_available=" << fit_->available()
                << " train=" << (old_version != fit_->model().version()) << " dft=" << dft_nodes_ << " nodes=" << nodes_
                << " calls=" << calls_ << " fraction=" << static_cast<double>(dft_nodes_) / nodes_
                << " abs_dE_atom=" << residual[0] << " max_dF=" << residual[1] << " update_dE_atom=" << update_delta
                << " max_dF_atom=" << atom_force_error << " prior_used=" << previous_prior
                << " noise_precision_used=" << previous_noise
                << " noise_precision_next=" << fit_->model().fitted_noise()
                << " prior_next=" << fit_->model().fitted_prior() << " max_dS=" << residual[2]
                << " feature_s=" << feature_sec << " predict_s=" << prediction_sec
                << " threshold_used=" << previous_threshold << " threshold_next=" << sampling_->force_threshold
                << " spilling=" << spill << " references=" << fit_->references()
                << " active=" << fit_->model().samples() << " regular=" << sampling_->regular
                << " strong=" << sampling_->strong << " interval=" << sampling_->deferred << " fits=" << sampling_->fits
                << " checks=" << sampling_->checks << " next_interval=" << sampling_->interval(md)
                << " rejected=" << sampling_->failures << " max_uF=" << sampling_->max_force
                << " max_uS=" << sampling_->max_stress << " reference_s=" << reference_sec << " update_s=" << fit_sec;
            log_ << row.str() << std::endl;
        });
    const Clock::time_point frame_start = Clock::now();
    broadcast(last_native_);
    const double frame_seconds = elapsed(frame_start);
    if (world_.rank() == 0)
    {
        log_ << " OTF_TRANSFER step=" << step + 1 << " gather_s=" << last_gather_seconds_
             << " decision_bcast_s=" << decision_seconds << " frame_bcast_s=" << frame_seconds
             << " frame_bytes=" << last_native_.size() * sizeof(double) << '\n';
    }
    return last_native_;
}

bool Controller::has_current_reference() const
{
    int current = 0;
    on_root([&] { current = !reference_lattice_.empty() && !last_ml_ && geometry(cell_) == last_geometry_; });
    Parallel::bcast_int(current, world_);
    return current;
}

void Controller::finish()
{
    on_root(
        [&]
        {
            if (fit_->model().pending() && db_->labels.size() >= param_.mdp.md_otf_warmup)
            {
                const int previous = fit_->model().version();
                fit_->refit(*features_, *db_);
                sampling_->fits += fit_->model().version() != previous;
            }
            if (!fit_->available() && fit_->model().pending())
            {
                log_ << " OTF_FINAL_FIT_DEFERRED reason=" << fit_->deferred_reason()
                     << " last_published_version=" << published_version_ << " pending=" << fit_->model().pending()
                     << std::endl;
            }
            if (fit_->available() && published_version_ != fit_->model().version())
            {
                log_ << " OTF_FINAL_MODEL directory="
                     << fit_->publish(param_.globalv.global_out_dir, *features_, *db_, true) << std::endl;
            }
        });
}

} // namespace Otf
} // namespace ModuleMD
