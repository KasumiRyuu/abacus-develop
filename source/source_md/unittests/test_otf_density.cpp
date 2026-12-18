#include "source_io/module_parameter/md_parameter.h"
#include "source_md/module_otf/otf_basis.h"
#include "source_md/module_otf/otf_density.h"
#include "source_md/module_otf/otf_features.h"
#include "source_md/module_otf/otf_model.h"
#include "source_md/module_snap/snap_descriptor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <gtest/gtest.h>
#include <vector>

namespace
{
using namespace ModuleMD::Otf;
using ModuleMD::SNAP::Neighbor;
using Vec = std::array<double, 3>;

TEST(OtfDensity, GaussianProjectionAndDistinctNeighborPairs)
{
    Neighbor a, b, outer;
    a.x = 1.2;
    b.x = 1.8 * 0.4;
    b.y = 1.8 * std::sqrt(1 - 0.4 * 0.4);
    outer.z = 6.5;
    std::vector<DensityDescriptor::Gradient> gradients;
    std::vector<double> one = DensityDescriptor::evaluate(1, {a}, gradients);
    EXPECT_TRUE(std::all_of(one.begin() + 12, one.end(), [](double x) { return x == 0; }));
    std::vector<double> both = DensityDescriptor::evaluate(1, {a, b}, gradients);
    ASSERT_EQ(both.size(), 125);
    // Interior Gaussian convolution of j_l(qr) gives exp[-(sigma*q)^2/2] j_l(qr).
    // The closest angular integration boundary is more than six widths away.
    EXPECT_NEAR(both[0], 0.0113732554776722, 1e-8);
    EXPECT_NEAR(both[1], 0.0178098940660270, 1e-8);
    EXPECT_NEAR(both[11], -0.0000722191282908, 1e-9);
    EXPECT_NEAR(both[12], 0.0127330101095592, 1e-8);
    EXPECT_NEAR(both[48], 0.00303590753485384, 1e-8);
    EXPECT_NEAR(both[76], -0.00060132621043817, 1e-8);
    EXPECT_NEAR(both[104], -0.00019049115789270, 1e-8);
    std::vector<double> extended = DensityDescriptor::evaluate(1, {a, b, outer}, gradients);
    EXPECT_NE(extended[0], both[0]);
    EXPECT_TRUE(std::equal(both.begin() + 12, both.end(), extended.begin() + 12));
    outer.z = 8;
    EXPECT_EQ(DensityDescriptor::evaluate(1, {outer}, gradients), std::vector<double>(125));
    EXPECT_EQ(gradients[0][2], std::vector<double>(125));
    outer.z = 8 - 1e-6;
    EXPECT_EQ(DensityDescriptor::evaluate(1, {outer}, gradients), std::vector<double>(125));
    EXPECT_EQ(gradients[0][2], std::vector<double>(125));
    // A cyclic permutation of axes is a proper rotation.
    for (Neighbor *p : {&a, &b})
    {
        const double x = p->x;
        p->x = p->y;
        p->y = p->z;
        p->z = x;
    }
    std::vector<double> rotated = DensityDescriptor::evaluate(1, {b, a}, gradients);
    for (std::size_t k = 0; k < both.size(); ++k)
    {
        EXPECT_NEAR(rotated[k], both[k], 1e-14);
    }
}

TEST(OtfDensity, SpeciesResolvedForcesAndStrainDifferentiateTheKernel)
{
    MD_para md;
    Features f({"H", "O"}, md);
    std::vector<Neighbor> atoms(3);
    atoms[0].x = 1.82;
    atoms[0].z = 0.54;
    atoms[1].x = -0.76;
    atoms[1].y = 1.94;
    atoms[1].element_index = 1;
    atoms[2].x = 1.27;
    atoms[2].y = -0.64;
    atoms[2].z = 2.11;
    const std::function<Design(const std::vector<Neighbor> &)> design = [&](const std::vector<Neighbor> &v)
    {
        Design d(4, f.columns(), true);
        f.add_center(d, 90, 0, 0, {1, 2, 3}, v);
        // Project four complete centers, including three isolated zero-density centers.
        for (int i = 1; i < 4; ++i)
        {
            f.add_center(d, 90, i, 0, {}, {});
        }
        return d;
    };
    const Design raw = design(atoms);
    std::vector<Neighbor> other = atoms;
    other[0].z += 0.41;
    ReferenceSpace basis;
    basis.select({design(other).environments[0]}, 5, 1e-9);
    const Design kernel = basis.project(raw);
    const double h = 2e-5;
    const std::function<void(const Design &, const Design &, int, double)> check =
        [&](const Design &plus, const Design &minus, int row, double divisor)
    {
        for (int j = 1; j < raw.columns; ++j)
        {
            EXPECT_NEAR(raw.row(row)[j], -(plus.row(0)[j] - minus.row(0)[j]) / divisor, 2e-8);
        }
        EXPECT_NEAR(
            kernel.row(row)[1], -(basis.project(plus).row(0)[1] - basis.project(minus).row(0)[1]) / divisor, 3e-7);
    };
    const std::array<double Neighbor::*, 3> coord = {&Neighbor::x, &Neighbor::y, &Neighbor::z};
    for (int i = 0; i < 3; ++i)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            std::vector<Neighbor> plus = atoms;
            std::vector<Neighbor> minus = atoms;
            plus[i].*coord[axis] += h;
            minus[i].*coord[axis] -= h;
            check(design(plus), design(minus), 1 + 3 * (i + 1) + axis, 2 * h);
        }
    }
    for (int k = 0; k < 6; ++k)
    {
        std::vector<Neighbor> plus = atoms;
        std::vector<Neighbor> minus = atoms;
        for (int i = 0; i < 3; ++i)
        {
            const int a = stress_axes[k][0];
            const int b = stress_axes[k][1];
            plus[i].*coord[a] += h * (atoms[i].*coord[b]);
            minus[i].*coord[a] -= h * (atoms[i].*coord[b]);
        }
        check(design(plus), design(minus), 13 + k, 180 * h);
    }
}
} // namespace
