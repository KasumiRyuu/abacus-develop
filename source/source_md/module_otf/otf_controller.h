#ifndef ABACUS_OTF_CONTROLLER_H
#define ABACUS_OTF_CONTROLLER_H

#include "otf_node_evaluator.h"
#include "source_base/module_parallel/para_world.h"

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

class UnitCell;
class MDCell;
class Parameter;
namespace ModuleESolver
{
class ESolver;
}

namespace ModuleMD
{
namespace Otf
{
class Features;
class Fit;
class Sampling;
struct Database;

/// @brief Select the force source on the MD root and publish each evaluated frame to its ranks.
class Controller final : public NodeEvaluator
{
  public:
    Controller(
        MDCell &cell,
        ModuleESolver::ESolver &solver,
        const Parameter &param,
        const Parallel::ParaWorld &world,
        std::ostream &log);
    Controller(
        UnitCell &cell,
        ModuleESolver::ESolver &solver,
        const Parameter &param,
        const Parallel::ParaWorld &world,
        std::ostream &log);
    const std::vector<double> &evaluate_native(
        int local,
        int step,
        bool final_node,
        bool replay);
    void finish();
    bool has_current_reference() const;
    Controller(Controller &&other);
    ~Controller() override;

    void evaluate(
        int local,
        int step,
        bool moved,
        double &energy,
        ModuleBase::matrix &stress) override;
    void checkpoint(int step, const std::function<void(const std::string &)> &write_integrator);

  private:
    void on_root(const std::function<void()> &task) const;
    std::vector<double> evaluate_reference(int local, int step);
    void broadcast(std::vector<double> &frame) const;
    void restore(int step, const std::vector<double> &current);
    void save(int step, const std::string &dir) const;
    UnitCell &cell_;
    MDCell *mdcell_ = nullptr;
    ModuleESolver::ESolver &solver_;
    const Parameter &param_;
    Parallel::ParaWorld world_;
    std::ostream &log_;
    int last_dft_ = -1;
    int nodes_ = 0;
    int dft_nodes_ = 0;
    int calls_ = 0;
    double last_gather_seconds_ = 0;
    bool last_ml_ = false;
    std::uint64_t fingerprint_ = 0;
    std::uint64_t recovery_id_ = 0;
    std::string run_;
    std::unique_ptr<Features> features_;
    std::unique_ptr<Fit> fit_;
    std::unique_ptr<Database> db_;
    std::unique_ptr<Sampling> sampling_;
    int seed_count_ = 0;
    int published_version_ = 0;
    std::vector<double> last_native_;
    std::vector<double> last_geometry_;
    std::vector<double> reference_lattice_;
};
} // namespace Otf
} // namespace ModuleMD
#endif // ABACUS_OTF_CONTROLLER_H
