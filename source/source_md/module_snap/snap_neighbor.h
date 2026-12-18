#ifndef ABACUS_SNAP_NEIGHBOR_H
#define ABACUS_SNAP_NEIGHBOR_H

#include "snap_descriptor.h"
#include "snap_model.h"
#include "source_base/constants.h"
#include "source_cell/module_neighlist/neighbor_atom.h"

#include <cstddef>

namespace ModuleMD
{
namespace SNAP
{
/// @brief Build a SNAP neighbor from a periodic image, with relative displacements and cutoff in angstrom.
inline Neighbor make_neighbor(
    const NeighborAtom &center,
    const NeighborAtom &neighbor,
    const double lat0,
    const ModelParameters &parameters)
{
    Neighbor result;
    result.x = (neighbor.position_x - center.position_x) * lat0 * ModuleBase::BOHR_TO_A;
    result.y = (neighbor.position_y - center.position_y) * lat0 * ModuleBase::BOHR_TO_A;
    result.z = (neighbor.position_z - center.position_z) * lat0 * ModuleBase::BOHR_TO_A;
    result.weight = parameters.element_weights[neighbor.atom_type];
    result.cutoff_radius = (parameters.element_radii[center.atom_type] + parameters.element_radii[neighbor.atom_type]) *
                           parameters.rcutfac;
    result.element_index = static_cast<std::size_t>(neighbor.atom_type);
    if (parameters.switchinner_flag)
    {
        const std::size_t center_type = static_cast<std::size_t>(center.atom_type);
        const std::size_t neighbor_type = static_cast<std::size_t>(neighbor.atom_type);
        result.sinner = 0.5 * (parameters.sinner[center_type] + parameters.sinner[neighbor_type]);
        result.dinner = 0.5 * (parameters.dinner[center_type] + parameters.dinner[neighbor_type]);
    }
    return result;
}
} // namespace SNAP
} // namespace ModuleMD
#endif // ABACUS_SNAP_NEIGHBOR_H
