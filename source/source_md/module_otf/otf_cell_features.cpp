#include "otf_features.h"

#include "source_base/constants.h"
#include "source_cell/module_neighlist/neighbor_search.h"
#include "source_cell/unitcell.h"
#include "source_md/module_snap/snap_neighbor.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ModuleMD
{
namespace Otf
{
Design Features::evaluate(const std::vector<double> &g, const std::vector<int> &counts, bool stress) const
{
    const long long atoms = std::accumulate(counts.begin(), counts.end(), 0LL);
    if (counts.size() != parameters_.elements.size() || atoms <= 0 || atoms > (INT_MAX - 7) / 3 ||
        std::any_of(counts.begin(), counts.end(), [](int n) { return n <= 0; }) ||
        g.size() != 9 + 3 * static_cast<std::size_t>(atoms) || !finite_values(g))
    {
        throw std::invalid_argument("Invalid OTF database geometry");
    }
    UnitCell cell;
    cell.ntype = static_cast<int>(counts.size());
    cell.nat = static_cast<int>(atoms);
    cell.lat0 = 1.0 / ModuleBase::BOHR_TO_A;
    cell.latvec = ModuleBase::Matrix3(g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8]);
    cell.omega = std::abs(cell.latvec.Det()) * std::pow(cell.lat0, 3);
    if (!(cell.omega > 0) || !std::isfinite(cell.omega))
    {
        throw std::invalid_argument("Invalid OTF database lattice");
    }
    cell.atoms = new Atom[counts.size()];
    cell.set_atom_flag = true;
    std::size_t at = 9;
    for (int t = 0; t < cell.ntype; ++t)
    {
        Atom &atom = cell.atoms[t];
        atom.na = counts[t];
        for (int i = 0; i < atom.na; ++i)
        {
            const ModuleBase::Vector3<double> frac(g[at], g[at + 1], g[at + 2]);
            at += 3;
            atom.tau.push_back(frac * cell.latvec);
        }
    }
    return evaluate(cell, stress);
}

Design Features::evaluate(UnitCell &cell, bool stress) const
{
    const double bohr = ModuleBase::BOHR_TO_A;
    const double volume = cell.omega * bohr * bohr * bohr;
    Design d(cell.nat, columns_, stress);
    NeighborSearch search;
    search.init(cell, parameters_.rcut * ModuleBase::ANGSTROM_AU);
    search.build_neighbors();
    const NeighborList &list = search.get_neighbor_list();
    const std::vector<NeighborAtom> &inside = search.get_inside_atoms();
    const std::vector<NeighborAtom> &all = search.get_all_atoms();
    std::vector<int> offsets(cell.ntype + 1, 0);
    for (int t = 0; t < cell.ntype; ++t)
    {
        offsets[t + 1] = offsets[t] + cell.atoms[t].na;
    }
    if (list.get_ncentral_atoms() != cell.nat || offsets.back() != cell.nat)
    {
        throw std::runtime_error("OTF requires a complete UnitCell");
    }
    std::vector<int> ids;
    std::vector<SNAP::Neighbor> neighbors;
    for (int i = 0; i < cell.nat; ++i)
    {
        const NeighborAtom &center = inside.at(i);
        neighbors.clear();
        ids.clear();
        for (int k = 0; k < list.get_numneigh(i); ++k)
        {
            const NeighborAtom &n = all.at(list.get_firstneigh(i)[k]);
            ids.push_back(offsets.at(n.atom_type) + n.atom_index);
            neighbors.push_back(SNAP::make_neighbor(center, n, cell.lat0, parameters_));
        }
        add_center(d, volume, offsets.at(center.atom_type) + center.atom_index, center.atom_type, ids, neighbors);
    }
    if (!finite_values(d.values))
    {
        throw std::runtime_error("Non-finite OTF geometry features");
    }
    return d;
}
} // namespace Otf
} // namespace ModuleMD
