#ifndef ABACUS_OTF_IONIC_SOLVER_H
#define ABACUS_OTF_IONIC_SOLVER_H

#include <iosfwd>
#include <memory>

class Parameter;
namespace ModuleESolver
{
class ESolver;
}
namespace ModuleMD
{
namespace Otf
{
bool run_offline(const Parameter &param, std::ostream &log);
std::unique_ptr<ModuleESolver::ESolver> ionic_solver(
    std::unique_ptr<ModuleESolver::ESolver> reference, const Parameter &param, std::ofstream &log);
} // namespace Otf
} // namespace ModuleMD
#endif
