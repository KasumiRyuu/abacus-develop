#include "otf_controller.h"

#include "otf_fit.h"
#include "otf_reference_frame.h"
#include "otf_sampling.h"
#include "source_base/module_parallel/para_mpi_func.h"
#include "source_cell/unitcell.h"
#include "source_io/module_parameter/md_restart_generation.h"
#include "source_io/module_parameter/parameter.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <utility>

namespace ModuleMD
{
namespace Otf
{
void Controller::save(int step, const std::string &dir) const
{
    std::ofstream out(dir + "OTF_STATE");
    out << "ABACUS_OTF 3 " << run_ << ' ' << fingerprint_ << ' ' << step << ' ' << nodes_ << ' ' << dft_nodes_ << ' '
        << calls_ << ' ' << last_dft_ << ' ' << last_ml_ << ' ' << recovery_id_ << '\n';
    write_values(out, last_geometry_);
    write_values(out, last_native_);
    out << seed_count_ << '\n';
    sampling_->save(out);
    fit_->save(out);
    db_->labels.save(out);
    out.close();
    if (!out)
    {
        throw std::runtime_error("Writing OTF_STATE failed");
    }
}

void Controller::restore(int step, const std::vector<double> &current)
{
    const std::string dir = param_.globalv.global_md_restart_dir;
    std::ifstream in(dir + "OTF_STATE");
    std::string magic;
    std::string extra;
    std::uint64_t id = 0;
    int version = 0;
    int g = -1;
    if (!(in >> magic >> version) || magic != "ABACUS_OTF")
    {
        throw std::runtime_error("Invalid OTF checkpoint header: " + dir);
    }
    if (version == 1 || version == 2)
    {
        throw std::runtime_error(
            "Legacy OTF checkpoint uses a different sampling policy and posterior. "
            "Start a new trajectory with md_otf_data and an exported training.otf database.");
    }
    if (version != 3 || !(in >> run_ >> id >> g >> nodes_ >> dft_nodes_ >> calls_ >> last_dft_ >> last_ml_) ||
        !ModuleIO::MdRestart::safe_name(run_, "run-") || g != step || nodes_ != static_cast<long long>(step) + 1 ||
        dft_nodes_ < 0 || dft_nodes_ > nodes_ || calls_ < dft_nodes_ || last_dft_ < -1 || last_dft_ > step)
    {
        throw std::runtime_error("OTF checkpoint step, history or electronic settings mismatch: " + dir);
    }
    std::uint64_t saved_recovery = 0;
    if (!(in >> saved_recovery))
    {
        throw std::runtime_error("Invalid OTF checkpoint recovery signature");
    }
    if (id != fingerprint_)
    {
        if (saved_recovery != recovery_id_)
        {
            throw std::runtime_error("OTF checkpoint electronic or sampling settings mismatch: " + dir);
        }
        // Keep the original identity of immutable raw labels after changing only the SCF iteration/retry budget.
        fingerprint_ = id;
        log_ << " OTF_RECOVERY restored with adjusted SCF iteration or retry budget" << std::endl;
    }
    last_geometry_.resize(current.size());
    const int n = cell_.nat;
    last_native_.resize(1 + 3 * n + (param_.inp.cal_stress ? 9 : 0));
    read_values(in, last_geometry_);
    read_values(in, last_native_);
    for (std::size_t i = 0; i < current.size(); ++i)
    {
        double error = current[i] - last_geometry_[i];
        if (i >= 9)
        {
            error -= std::round(error);
        }
        if (std::abs(error) > 2e-7 * (1 + std::abs(current[i])))
        {
            throw std::runtime_error("OTF checkpoint cell or positions mismatch");
        }
    }
    if (!(in >> seed_count_) || seed_count_ < 0)
    {
        throw std::runtime_error("Invalid OTF seed count");
    }
    sampling_->restore(in, param_.mdp, step);
    fit_->restore(in, db_->counts.size(), false);
    db_->labels.restore(in, step, n, 1 + 3 * n + (param_.inp.cal_stress ? 6 : 0), seed_count_);
    if (fit_->model().samples() > db_->labels.size() ||
        (!param_.mdp.md_otf_max_frames && fit_->model().samples() != db_->labels.size()) || in >> extra)
    {
        throw std::runtime_error("OTF state sample count or length mismatch");
    }
    report_uncommitted(dir, run_, fingerprint_, step, log_);
    log_ << " OTF restored " << dir << " raw labels for this trajectory are indexed by step under otf/raw/" << run_
         << '\n';
}

void Controller::checkpoint(int step, const std::function<void(const std::string &)> &write_integrator)
{
    std::string dir;
    on_root([&] { dir = new_generation(param_.globalv.global_out_dir); });
    Parallel::bcast_string(dir, world_);
    write_integrator(dir);
    on_root(
        [&]
        {
            save(step, dir);
            fit_->save_database(dir + "training.otf", *db_);
            publish_generation(param_.globalv.global_out_dir, dir, step);
            log_ << " OTF_CHECKPOINT step=" << step + 1 << " directory=" << dir << std::endl;
        });
}
} // namespace Otf
} // namespace ModuleMD
