#ifndef ABACUS_OTF_REFERENCE_FRAME_H
#define ABACUS_OTF_REFERENCE_FRAME_H

#include <array>
#include <cstdint>
#include <vector>

class MDCell;
class UnitCell;
class Parameter;
namespace ModuleBase
{
class matrix;
}

namespace Parallel
{
class ParaWorld;
}

namespace ModuleESolver
{
class ESolver;
}

namespace ModuleMD
{
namespace Otf
{
/// @brief Pack the lattice in angstrom and fractional positions in type-major atom order.
std::vector<double> geometry(const UnitCell &cell);
std::uint64_t electronic_signature(const Parameter &param, const UnitCell &cell);
std::uint64_t fingerprint(const Parameter &param, const UnitCell &cell);
std::uint64_t recovery_fingerprint(const Parameter &param, const UnitCell &cell);
/// @brief Evaluate a KS frame in Ry, Ry/Bohr and, when requested, Ry/Bohr^3 on all MD ranks.
std::vector<double> reference(
    ModuleESolver::ESolver &solver,
    UnitCell &cell,
    const Parallel::ParaWorld &world,
    int local_step,
    bool stress);
/// @brief Diagonal external pressure offsets in the solver stress units, Ry/Bohr^3.
std::array<double, 3> external_pressure(const Parameter &param);
/// @brief Convert a solver frame to eV and angstrom units with six internal stress components.
std::vector<double> training_units(const std::vector<double> &native, int atoms, const Parameter &param);
std::vector<double> solver_units(const std::vector<double> &values, int atoms, const Parameter &param);
/// @brief Deliver energy, forces and configurational stress in the integrator's Hartree units.
void publish(
    MDCell &cell,
    const std::vector<double> &native,
    bool cal_stress,
    double &energy,
    ModuleBase::matrix &stress);
} // namespace Otf
} // namespace ModuleMD
#endif // ABACUS_OTF_REFERENCE_FRAME_H
