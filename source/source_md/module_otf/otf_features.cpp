#include "otf_features.h"
#include "otf_density.h"

#include "source_io/module_parameter/md_parameter.h"

#include <cmath>
#include <complex>
#include <stdexcept>
#include <utility>

namespace ModuleMD
{
namespace Otf
{
const int stress_axes[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};

int Features::angular_order(const MD_para &md, int species)
{
    if (md.md_otf_twojmax < 0)
    {
        return species == 1 && md.md_otf_basis_limit != 0 ? 5 : 2;
    }
    return md.md_otf_twojmax;
}

namespace
{
void add_derivative(
    Design &d,
    int center,
    int row,
    const std::vector<double> &db,
    double scale)
{
    if (d.derivatives.empty())
    {
        return;
    }
    std::vector<double> &local = d.derivatives[center][row];
    local.resize(db.size());
    for (std::size_t j = 0; j < db.size(); ++j)
    {
        local[j] += scale * db[j];
    }
}

SNAP::ModelParameters parameters(const std::vector<std::string> &elements, const MD_para &md)
{
    SNAP::ModelParameters p;
    p.elements = elements;
    p.rcut = md.md_otf_descriptor == "density" ? DensityDescriptor::radial_cutoff : md.md_otf_rcut;
    p.rcutfac = 1.0;
    p.rfac0 = 0.99363;
    p.twojmax = Features::angular_order(md, elements.size());
    p.chem_flag = true;
    p.element_radii.assign(elements.size(), p.rcut * 0.5);
    p.element_weights.assign(elements.size(), 1.0);
    if (elements.empty() || elements.size() > 6 || p.twojmax < 1 || p.twojmax > 6)
    {
        throw std::invalid_argument("Unsupported OTF angular order or element count for the dense posterior");
    }
    return p;
}
} // namespace

Features::Features(const std::vector<std::string> &elements, const MD_para &md)
    : parameters_(parameters(elements, md)), collect_environments_(md.md_otf_basis_limit != 0)
{
    const std::size_t n = elements.size();
    if (md.md_otf_descriptor == "density")
    {
        if (!collect_environments_)
        {
            throw std::invalid_argument("The OTF density descriptor requires a local kernel");
        }
        columns_ = 1 + n * DensityDescriptor::width(n);
        return;
    }
    if (md.md_otf_descriptor != "snap")
    {
        throw std::invalid_argument("Unknown OTF descriptor");
    }
    snap_.reset(new SNAP::DescriptorEvaluator(parameters_));
    const std::size_t count = 1 + snap_->bispectrum_size() * n * n * n * n;
    if (count > 2048)
    {
        throw std::invalid_argument("OTF coefficient count exceeds 2048: " + std::to_string(count));
    }
    columns_ = static_cast<int>(count);
    for (std::size_t t = 0; t < n; ++t)
    {
        self_.push_back(snap_->compute_bispectrum(snap_->accumulate_u({}, t)));
    }
}

void Features::add_center(
    Design &d,
    double volume,
    int center,
    int type,
    const std::vector<int> &ids,
    const std::vector<SNAP::Neighbor> &neighbors) const
{
    if (center < 0 || center >= d.atoms || type < 0 || static_cast<std::size_t>(type) >= parameters_.elements.size() ||
        ids.size() != neighbors.size() || d.columns != columns_ || !(volume > 0) || !std::isfinite(volume))
    {
        throw std::invalid_argument("Invalid OTF center geometry");
    }
    std::vector<std::complex<double>> u;
    std::vector<DensityDescriptor::Gradient> derivatives;
    std::vector<double> B;
    if (snap_)
    {
        u = snap_->accumulate_u(neighbors, type);
        B = snap_->compute_bispectrum(u);
    }
    else
    {
        B = DensityDescriptor::evaluate(parameters_.elements.size(), neighbors, derivatives);
    }
    const std::size_t first = 1 + type * B.size();
    d.row(0)[0] += 1.0;
    for (std::size_t j = 0; j < B.size(); ++j)
    {
        d.row(0)[first + j] += B[j] - (snap_ ? self_[type][j] : 0.0);
    }
    if (collect_environments_)
    {
        d.environments.resize(d.atoms);
        d.derivatives.resize(d.atoms);
        d.environments[center] = {static_cast<int>(first), B};
    }
    for (std::size_t k = 0; k < neighbors.size(); ++k)
    {
        const int atom = ids[k];
        if (atom < 0 || atom >= d.atoms)
        {
            throw std::invalid_argument("Invalid OTF neighbor ID");
        }
        const double delta[3] = {neighbors[k].x, neighbors[k].y, neighbors[k].z};
        for (int axis = 0; axis < 3; ++axis)
        {
            const std::vector<double> db =
                snap_ ? snap_->neighbor_derivative(u, neighbors[k], axis) : std::move(derivatives[k][axis]);
            double *fc = d.row(1 + 3 * center + axis) + first;
            double *fj = d.row(1 + 3 * atom + axis) + first;
            // A periodic self-image contributes to stress while its two Cartesian force terms cancel.
            if (center != atom)
            {
                const int center_row = 1 + 3 * center + axis;
                add_derivative(d, center, center_row, db, 1.0);
                const int atom_row = 1 + 3 * atom + axis;
                add_derivative(d, center, atom_row, db, -1.0);
                for (std::size_t j = 0; j < db.size(); ++j)
                {
                    fc[j] += db[j];
                    fj[j] -= db[j];
                }
            }
            if (!d.stress)
            {
                continue;
            }
            for (int s = 0; s < 6; ++s)
            {
                const int a = stress_axes[s][0];
                const int b = stress_axes[s][1];
                if (a != axis && b != axis)
                {
                    continue;
                }
                const double scale = -delta[a == axis ? b : a] / (volume * (a == b ? 1.0 : 2.0));
                const int stress_row = 1 + 3 * d.atoms + s;
                add_derivative(d, center, stress_row, db, scale);
                double *stress = d.row(1 + 3 * d.atoms + s) + first;
                for (std::size_t j = 0; j < db.size(); ++j)
                {
                    stress[j] += scale * db[j];
                }
            }
        }
    }
}
} // namespace Otf
} // namespace ModuleMD
