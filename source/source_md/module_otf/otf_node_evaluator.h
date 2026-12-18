#ifndef ABACUS_OTF_NODE_EVALUATOR_H
#define ABACUS_OTF_NODE_EVALUATOR_H

namespace ModuleBase
{
class matrix;
}

namespace ModuleMD
{
namespace Otf
{
/// @brief Evaluate one MD force node in the integrator's Hartree units.
class NodeEvaluator
{
  public:
    virtual ~NodeEvaluator() = default;
    /// The global step counts from zero across restarts. The local step restarts at zero.
    virtual void evaluate(
        int local_step,
        int global_step,
        bool moved,
        double &energy,
        ModuleBase::matrix &stress) = 0;
};
} // namespace Otf
} // namespace ModuleMD
#endif
