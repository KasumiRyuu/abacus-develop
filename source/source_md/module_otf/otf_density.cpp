#include "otf_density.h"

#include "source_base/constants.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ModuleMD
{
namespace Otf
{
constexpr double DensityDescriptor::radial_cutoff;
constexpr double DensityDescriptor::angular_cutoff;
namespace
{
constexpr int grid = 1000;
constexpr int radial_size = 12;
// Retain spherical Bessel roots up to the eighth zero of j_0 in the angular channel.
constexpr int modes[] = {8, 7, 7, 6};
constexpr int start[] = {0, 8, 15, 22};
constexpr int angular_modes = 28;
constexpr int angular_size = 113;
constexpr double sigma = 0.5; // Gaussian width in angstrom.
using Row = std::array<double, radial_size + angular_modes>;
using Vec = std::array<double, 3>;

// Regular spherical Bessel function. The power series avoids cancellation close to zero.
double spherical_bessel(int l, double x)
{
    if (x < 1)
    {
        double term = 1;
        for (int j = 1; j <= l; ++j)
        {
            term *= x / (2 * j + 1);
        }
        double sum = term;
        for (int k = 1; k <= 12; ++k)
        {
            term *= -x * x / (2 * k * (2 * l + 2 * k + 1));
            sum += term;
        }
        return sum;
    }
    double current = std::sin(x) / x;
    double previous = std::cos(x) / x;
    for (int j = 0; j < l; ++j)
    {
        const double next = (2 * j + 1) * current / x - previous;
        previous = current;
        current = next;
    }
    return current;
}

std::vector<double> roots(int l, int count)
{
    std::vector<double> zeros;
    double left = 0.1;
    while (static_cast<int>(zeros.size()) < count)
    {
        const double right = left + ModuleBase::PI / 4;
        if (spherical_bessel(l, left) * spherical_bessel(l, right) < 0)
        {
            double lo = left;
            double hi = right;
            const bool positive = spherical_bessel(l, left) > 0;
            for (int k = 0; k < 48; ++k)
            {
                const double mid = (lo + hi) / 2;
                if ((spherical_bessel(l, mid) > 0) == positive)
                {
                    lo = mid;
                }
                else
                {
                    hi = mid;
                }
            }
            zeros.push_back((lo + hi) / 2);
        }
        left = right;
    }
    return zeros;
}

// exp[-(r^2+s^2)/(2 sigma^2)] times the modified spherical Bessel functions i_l(rs/sigma^2).
std::array<double, 4> gaussian_projection(double r, double s)
{
    const double x = r * s / (sigma * sigma);
    std::array<double, 4> g{};
    if (x < 1)
    {
        double first = std::exp(-(r * r + s * s) / (2 * sigma * sigma));
        for (int l = 0; l < 4; ++l)
        {
            double term = first;
            g[l] = term;
            for (int k = 1; k <= 10; ++k)
            {
                term *= x * x / (2 * k * (2 * l + 2 * k + 1));
                g[l] += term;
            }
            first *= x / (2 * l + 3);
        }
        return g;
    }
    const double near = std::exp(-(r - s) * (r - s) / (2 * sigma * sigma));
    const double far = std::exp(-(r + s) * (r + s) / (2 * sigma * sigma));
    g[0] = (near - far) / (2 * x);
    g[1] = (near + far) / (2 * x) - g[0] / x;
    for (int l = 1; l < 3; ++l)
    {
        g[l + 1] = g[l - 1] - (2 * l + 1) * g[l] / x;
    }
    return g;
}

// One immutable table per channel. Values use the bohr-normalized basis, while distances
// and the derivatives consumed by the MD solver use angstrom.
class RadialTable
{
  public:
    RadialTable(double cutoff, bool angular)
        : cutoff_(cutoff), step_(cutoff / grid), size_(angular ? angular_modes : radial_size), data_(grid + 1),
          slope_(grid + 1)
    {
        std::vector<Row> basis(grid + 1);
        std::array<int, angular_modes> orders{};
        // The two blocks carry different powers of length. Preserve the bohr convention
        // of this descriptor even when the solver uses a rounded unit conversion.
        const double descriptor_bohr = 0.529177249;
        const double prefactor =
            4 * ModuleBase::PI * std::pow(descriptor_bohr / (2 * ModuleBase::PI * sigma * sigma), 1.5);
        int col = 0;
        for (int l = 0; l <= (angular ? 3 : 0); ++l)
        {
            for (double z : roots(l, angular ? modes[l] : radial_size))
            {
                orders[col] = l;
                // Integral from 0 to R of r^2 j_l(z r/R)^2 for a Dirichlet zero z.
                const double norm = std::sqrt(cutoff * cutoff * cutoff / 2) * std::abs(spherical_bessel(l + 1, z));
                for (int j = 1; j <= grid; ++j)
                {
                    const double s = j * step_;
                    basis[j][col] = prefactor * step_ * s * s * spherical_bessel(l, z * j / grid) / norm;
                }
                ++col;
            }
        }
        const double cutoff_slope = -0.5 * ModuleBase::PI / grid * std::sin(ModuleBase::PI / grid);
        for (int i = 1; i < grid; ++i)
        {
            const double r = i * step_;
            for (int j = 1; j <= grid; ++j)
            {
                const double s = j * step_;
                const std::array<double, 4> g = gaussian_projection(r, s);
                for (int k = 0; k < size_; ++k)
                {
                    data_[i][k] += basis[j][k] * g[orders[k]];
                }
                if (i == 1)
                {
                    // Differentiate the Gaussian/Bessel convolution at the first mesh point.
                    std::array<double, 4> dg{};
                    dg[0] = (s * g[1] - r * g[0]) / (sigma * sigma);
                    for (int l = 1; l <= 3; ++l)
                    {
                        dg[l] = (s * g[l - 1] - r * g[l]) / (sigma * sigma) - (l + 1) * g[l] / r;
                    }
                    for (int k = 0; k < size_; ++k)
                    {
                        slope_[1][k] += step_ * basis[j][k] * dg[orders[k]];
                    }
                }
            }
            const double cutoff_weight = 0.5 * (1 + std::cos(ModuleBase::PI * i / grid));
            for (int k = 0; k < size_; ++k)
            {
                if (i == 1)
                {
                    slope_[1][k] = cutoff_weight * slope_[1][k] + cutoff_slope * data_[1][k];
                }
                data_[i][k] *= cutoff_weight;
            }
        }
        // C2 cubic spline in mesh units: prescribed left slope, zero right curvature.
        // The interior slope equations have diagonals (1,4,1), with (1,2) at the cutoff.
        std::vector<double> reciprocal(grid + 1);
        for (int i = 2; i <= grid; ++i)
        {
            const int next = std::min(i + 1, grid);
            reciprocal[i] = 1.0 / ((i == grid ? 2.0 : 4.0) - reciprocal[i - 1]);
            for (int k = 0; k < size_; ++k)
            {
                slope_[i][k] = (3 * (data_[next][k] - data_[i - 1][k]) - slope_[i - 1][k]) * reciprocal[i];
            }
        }
        for (int i = grid - 1; i > 1; --i)
        {
            for (int k = 0; k < size_; ++k)
            {
                slope_[i][k] -= reciprocal[i] * slope_[i + 1][k];
            }
        }
    }
    void interpolate(double r, double *f, double *df) const
    {
        if (r >= cutoff_)
        {
            return;
        }
        const double index = r / step_;
        const int i = std::max(1, std::min(static_cast<int>(index), grid - 1));
        const double t = index - i;
        for (int k = 0; k < size_; ++k)
        {
            const double delta = data_[i + 1][k] - data_[i][k];
            const double b = 3 * delta - 2 * slope_[i][k] - slope_[i + 1][k];
            const double c = slope_[i][k] + slope_[i + 1][k] - 2 * delta;
            f[k] = data_[i][k] + t * (slope_[i][k] + t * (b + t * c));
            df[k] = (slope_[i][k] + t * (2 * b + 3 * t * c)) / step_;
        }
    }

  private:
    double cutoff_;
    double step_;
    int size_;
    std::vector<Row> data_, slope_;
};

struct Atom
{
    std::size_t type;
    double r;
    Vec u;
    Row f{}, df{};
};
} // namespace

int DensityDescriptor::width(int species) { return species * (radial_size + species * angular_size); }

std::vector<double> DensityDescriptor::evaluate(
    int species, const std::vector<SNAP::Neighbor> &neighbors, std::vector<Gradient> &gradients)
{
    static const RadialTable radial(radial_cutoff, false);
    static const RadialTable angular(angular_cutoff, true);
    const double radial_weight = std::sqrt(0.1 / (4 * ModuleBase::PI));
    const int width_local = width(species);
    std::vector<double> result(width_local);
    gradients.resize(neighbors.size());
    std::vector<Atom> atoms;
    atoms.reserve(neighbors.size());
    for (std::size_t i = 0; i < neighbors.size(); ++i)
    {
        const SNAP::Neighbor &n = neighbors[i];
        const double r = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
        if (!(r > 0) || !std::isfinite(r) || n.element_index >= static_cast<std::size_t>(species))
        {
            throw std::invalid_argument("Invalid neighbor in OTF density descriptor");
        }
        atoms.emplace_back();
        Atom &a = atoms.back();
        a.type = n.element_index;
        a.r = r;
        a.u = {n.x / r, n.y / r, n.z / r};
        radial.interpolate(r, a.f.data(), a.df.data());
        angular.interpolate(r, a.f.data() + radial_size, a.df.data() + radial_size);
        for (std::vector<double> &g : gradients[i])
        {
            g.assign(width_local, 0);
        }
        for (int k = 0; k < radial_size; ++k)
        {
            const int col = a.type * radial_size + k;
            result[col] += radial_weight * a.f[k];
            for (int d = 0; d < 3; ++d)
            {
                gradients[i][d][col] = radial_weight * a.df[k] * a.u[d];
            }
        }
    }
    // The spherical harmonic addition theorem evaluates the power spectrum in terms of
    // Legendre polynomials. Omitting i == j subtracts precisely the same-neighbor term.
    std::vector<std::array<double, 4>> moments(species * angular_modes);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        const Atom &a = atoms[i];
        if (a.r >= angular_cutoff)
        {
            continue;
        }
        std::fill(moments.begin(), moments.end(), std::array<double, 4>{});
        for (std::size_t j = 0; j < atoms.size(); ++j)
        {
            const Atom &b = atoms[j];
            if (i == j || b.r >= angular_cutoff)
            {
                continue;
            }
            const double c = a.u[0] * b.u[0] + a.u[1] * b.u[1] + a.u[2] * b.u[2];
            const double p[] = {1, c, (3 * c * c - 1) / 2, c * (5 * c * c - 3) / 2};
            const double dp[] = {0, 1, 3 * c, (15 * c * c - 3) / 2};
            Vec dc;
            for (int d = 0; d < 3; ++d)
            {
                dc[d] = (b.u[d] - c * a.u[d]) / a.r;
            }
            for (int l = 0; l < 4; ++l)
            {
                for (int n = 0; n < modes[l]; ++n)
                {
                    const int k = start[l] + n;
                    const double f = b.f[radial_size + k];
                    std::array<double, 4> &m = moments[b.type * angular_modes + k];
                    m[0] += f * p[l];
                    for (int d = 0; d < 3; ++d)
                    {
                        m[d + 1] += f * dp[l] * dc[d];
                    }
                }
            }
        }
        for (int type = 0; type < species; ++type)
        {
            int k = 0;
            for (int l = 0; l < 4; ++l)
            {
                const double filter = 1 + 0.002 * l * l * (l + 1) * (l + 1);
                // sqrt(8 pi^2/(2l+1)) times (2l+1)/(4 pi) from the addition theorem.
                const double scale = std::sqrt(0.9 * (2 * l + 1) / 2) / (filter * filter);
                for (int n = 0; n < modes[l]; ++n)
                {
                    for (int m = n; m < modes[l]; ++m, ++k)
                    {
                        const int b = start[l] + n;
                        const int c = start[l] + m;
                        const std::array<double, 4> &mb = moments[type * angular_modes + b];
                        const std::array<double, 4> &mc = moments[type * angular_modes + c];
                        const double factor = scale * (m == n ? 1.0 : std::sqrt(2.0));
                        const int col = radial_size * species + (a.type * species + type) * angular_size + k;
                        const int reverse = radial_size * species + (type * species + a.type) * angular_size + k;
                        result[col] += factor * a.f[radial_size + b] * mc[0];
                        for (int d = 0; d < 3; ++d)
                        {
                            gradients[i][d][col] +=
                                factor * (a.df[radial_size + b] * a.u[d] * mc[0] + a.f[radial_size + b] * mc[d + 1]);
                            gradients[i][d][reverse] +=
                                factor * (a.df[radial_size + c] * a.u[d] * mb[0] + a.f[radial_size + c] * mb[d + 1]);
                        }
                    }
                }
            }
        }
    }
    // A near-empty density must not be amplified to a unit reference. Below the
    // normalization floor its fourth-power kernel is negligible at double precision.
    if (std::inner_product(result.begin(), result.end(), result.begin(), 0.0) < 1e-20)
    {
        std::fill(result.begin(), result.end(), 0.0);
        for (Gradient &gradient : gradients)
        {
            for (std::vector<double> &g : gradient)
            {
                std::fill(g.begin(), g.end(), 0.0);
            }
        }
    }
    return result;
}
} // namespace Otf
} // namespace ModuleMD
