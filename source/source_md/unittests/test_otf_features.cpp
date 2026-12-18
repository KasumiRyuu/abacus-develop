#include "source_io/module_parameter/md_parameter.h"
#include "source_md/module_otf/otf_basis.h"
#include "source_md/module_otf/otf_features.h"
#include "source_md/module_otf/otf_model.h"
#include "source_md/module_snap/snap_descriptor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <vector>

namespace
{
using namespace ModuleMD::Otf;
using ModuleMD::SNAP::Neighbor;
using Vec = std::array<double, 3>;

Design pair_design(const Features &f, Vec pos, double volume)
{
    Design d(2, f.columns(), true);
    for (int i = 0; i < 2; ++i)
    {
        Neighbor n;
        const double sign = i ? -1 : 1;
        n.x = sign * pos[0];
        n.y = sign * pos[1];
        n.z = sign * pos[2];
        n.element_index = 1 - i;
        f.add_center(d, volume, i, i, {1 - i}, {n});
    }
    return d;
}

TEST(OtfFeatures, IsolatedAtomicEnvironmentHasOnlyTheEnergyBias)
{
    MD_para md;
    Features f({"H", "O"}, md);
    Design d(1, f.columns(), true);
    f.add_center(d, 30.0, 0, 1, {}, {});
    EXPECT_EQ(d.values.front(), 1.0);
    EXPECT_TRUE(std::all_of(d.values.begin() + 1, d.values.end(), [](double x) { return x == 0.0; }));
}

TEST(OtfFeatures, EveryEnergyColumnHasConsistentCoordinateAndStrainDerivatives)
{
    MD_para md;
    md.md_otf_descriptor = "snap";
    Features f({"A", "B"}, md);
    const Vec pos = {{1.23, 0.74, -0.62}};
    const double vol = 16.5;
    const double h = 1e-5;
    ReferenceSpace basis;
    basis.select(pair_design(f, {{2.1, 0.9, 0.8}}, vol).environments, 3000, 1e-9);
    const std::function<void(const Design &, const Design &, const Design &, int, double)> check =
        [&](const Design &base, const Design &plus, const Design &minus, int row, double denominator)
    {
        for (int j = 0; j < base.columns; ++j)
        {
            EXPECT_NEAR(base.row(row)[j], -(plus.row(0)[j] - minus.row(0)[j]) / denominator, 1e-6);
        }
    };
    Design base = pair_design(f, pos, vol);
    Design kernel = basis.project(base);
    for (int axis = 0; axis < 3; ++axis)
    {
        Vec a = pos;
        Vec b = pos;
        a[axis] += h;
        b[axis] -= h;
        Design plus = pair_design(f, a, vol);
        Design minus = pair_design(f, b, vol);
        check(kernel, basis.project(plus), basis.project(minus), 4 + axis, 2 * h);
        for (int j = 0; j < f.columns(); ++j)
        {
            EXPECT_NEAR(base.row(4 + axis)[j], -(plus.row(0)[j] - minus.row(0)[j]) / (2 * h), 1e-6);
            EXPECT_NEAR(base.row(1 + axis)[j], -base.row(4 + axis)[j], 1e-12);
        }
    }
    for (int k = 0; k < 6; ++k)
    {
        const int i = stress_axes[k][0];
        const int j = stress_axes[k][1];
        Vec a = pos;
        Vec b = pos;
        a[i] += h * pos[j];
        b[i] -= h * pos[j];
        Design plus = pair_design(f, a, vol);
        Design minus = pair_design(f, b, vol);
        check(kernel, basis.project(plus), basis.project(minus), 7 + k, 2 * h * vol);
        for (int col = 0; col < f.columns(); ++col)
        {
            EXPECT_NEAR(base.row(7 + k)[col], -(plus.row(0)[col] - minus.row(0)[col]) / (2 * h * vol), 1e-6);
        }
    }
}

TEST(OtfFeatures, SelfImagesCarryVirialAndCancelForces)
{
    MD_para md;
    Features f({"X"}, md);
    Design d(1, f.columns(), true);
    Neighbor a;
    Neighbor b;
    a.x = 2.2;
    b.x = -2.2;
    f.add_center(d, 20, 0, 0, {0, 0}, {a, b});
    bool nonzero = false;
    for (int j = 0; j < f.columns(); ++j)
    {
        for (int k = 1; k < 4; ++k)
        {
            EXPECT_EQ(0, d.row(k)[j]);
        }
        nonzero = nonzero || std::abs(d.row(4)[j]) > 1e-8;
    }
    EXPECT_TRUE(nonzero);
}
} // namespace
