#include "source_io/module_parameter/md_parameter.h"
#include "source_md/module_otf/otf_basis.h"
#include "source_md/module_otf/otf_checkpoint.h"
#include "source_md/module_otf/otf_features.h"
#include "source_md/module_otf/otf_model.h"
#include "source_md/module_otf/otf_sampling.h"
#include "source_md/module_snap/snap_descriptor.h"

#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace
{
using namespace ModuleMD::Otf;
using ModuleMD::SNAP::Neighbor;

TEST(OtfBasis, SpeciesProjectionSelectionSpillingAndForceRows)
{
    ReferenceSpace basis;
    const std::vector<Environment> centers{{1, {2, 0}}, {1, {4, 0}}, {1, {0, 1}}, {3, {1, 1}}};
    EXPECT_DOUBLE_EQ(basis.spilling(centers), 1);
    basis.select(centers, 1, 1e-9);
    EXPECT_EQ(2, basis.size());
    EXPECT_TRUE(basis.sufficient(2, 1));
    EXPECT_FALSE(basis.sufficient(2, 2));
    basis.select(centers, 2, 1e-9);
    EXPECT_EQ(3, basis.size());
    Design raw(1, 5, true);
    EXPECT_NEAR(basis.spilling({centers[0]}), 0, 1e-12);
    EXPECT_NEAR(basis.spilling({{1, {1, 1}}}), 0.875, 1e-12);
    raw.row(0)[0] = 1;
    raw.environments = {{1, {1, 1}}};
    raw.derivatives.resize(1);
    raw.derivatives[0][1] = {0, 2};
    const Design selected = basis.project(raw);
    ASSERT_EQ(selected.columns, 4);
    EXPECT_NEAR(selected.row(0)[1], 0.25, 1e-12);
    EXPECT_NEAR(selected.row(1)[1], -1, 1e-12);
    EXPECT_NEAR(selected.row(1)[2], 1, 1e-12);
    EXPECT_EQ(selected.row(0)[3], 0);
    EXPECT_THROW(basis.expand({1, 2, 3, 4}, 5), std::runtime_error);
    std::stringstream saved;
    basis.save(saved);
    ReferenceSpace other;
    other.restore(saved, 5, 2, 2);
    EXPECT_EQ(other.project(raw).values, selected.values);
    MD_para md;
    md.md_otf_criterion = "spilling";
    md.md_otf_force_tol = 0.25;
    Prediction p;
    p.valid = true;
    p.force_sigma = 1e6;
    Sampling policy(md.md_otf_force_tol);
    EXPECT_STREQ("accepted", policy.decide_step(md, p, 0.25, true, false, 1).reason);
    EXPECT_STREQ("high", policy.decide_step(md, p, 0.9, true, false, 1).reason);
}

TEST(OtfBasis, ReadsHistoricalLinearDirectionsAndUsesTheSelfDensityForIsolatedAtoms)
{
    std::stringstream old("1\n1\n2\n1 0\n");
    ReferenceSpace legacy;
    legacy.restore(old, 3, 1, 2);
    Design linear(1, 3, false);
    linear.values = {1, 7, -2, 0, 3, 0, 0, 4, 0, 0, 5, 0};
    EXPECT_EQ(legacy.project(linear).values, (std::vector<double>{1, 7, 0, 3, 0, 4, 0, 5}));
    EXPECT_EQ(legacy.expand({4, 6}, 3), (std::vector<double>{4, 6, 0}));
    MD_para md;
    md.md_otf_descriptor = "snap";
    Features f({"Si"}, md);
    Design atom(1, f.columns(), true);
    f.add_center(atom, 1000, 0, 0, {}, {});
    ReferenceSpace basis;
    basis.select(atom.environments, 3000, 1e-9);
    ASSERT_EQ(basis.size(), 1);
    const Design isolated = basis.project(atom);
    EXPECT_NEAR(isolated.row(0)[1], 1, 1e-12);
    for (int i = 1; i < isolated.rows; ++i)
    {
        EXPECT_DOUBLE_EQ(isolated.row(i)[1], 0);
    }
}

TEST(OtfBasis, ThreeThousandLocalEnvironmentsSurviveSelectionAndRestore)
{
    MD_para md;
    md.md_otf_descriptor = "snap";
    md.md_otf_twojmax = 6;
    md.md_otf_basis_limit = 3000;
    Features features({"Si"}, md);
    ModuleMD::SNAP::DescriptorEvaluator evaluator(features.model_parameters());
    std::mt19937 rng(145721);
    std::normal_distribution<double> sample;
    std::uniform_real_distribution<double> radius(1.2, 4.8);
    std::vector<Environment> centers;
    std::vector<Neighbor> neighbors;
    for (int i = 0; i < 3001; ++i)
    {
        neighbors.resize(5 + i % 12);
        for (Neighbor &v : neighbors)
        {
            v.x = sample(rng);
            v.y = sample(rng);
            v.z = sample(rng);
            const double scale = radius(rng) / std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
            v.x *= scale;
            v.y *= scale;
            v.z *= scale;
        }
        centers.push_back({1, evaluator.compute_bispectrum(evaluator.accumulate_u(neighbors, 0))});
    }
    ReferenceSpace basis;
    // These physical environments are correlated. Retain their weak spectral
    // directions here so this test exercises the capacity bound itself.
    basis.select(centers, 3000, 1e-14);
    ASSERT_EQ(basis.size(), 3000);
    Design raw(1, features.columns(), false);
    raw.row(0)[0] = 1;
    raw.environments = {centers.back()};
    raw.derivatives.resize(1);
    const std::vector<std::complex<double>> u = evaluator.accumulate_u(neighbors, 0);
    for (int axis = 0; axis < 3; ++axis)
    {
        raw.derivatives[0][axis + 1] = evaluator.neighbor_derivative(u, neighbors.front(), axis);
    }
    const Design projected = basis.project(raw);
    ASSERT_EQ(projected.columns, 3001);
    EXPECT_TRUE(finite_values(projected.values));
    std::stringstream archive;
    basis.save(archive);
    ReferenceSpace restored;
    restored.restore(archive, features.columns(), 1, 3000);
    EXPECT_EQ(restored.project(raw).values, projected.values);
    std::vector<Label> records(2);
    records[0].values = {0.1, 0.2, 0.3, -0.4};
    records[1].values = {0.3, 0.6, 0.2, -0.5};
    Posterior posterior(projected.columns, md);
    posterior.configure_weights(records, 0, 1, false);
    for (const Label &frame : records)
    {
        posterior.observe(projected, frame.values);
    }
    posterior.commit(projected);
    const Prediction result = posterior.predict(restored.project(raw));
    ASSERT_TRUE(result.valid);
    EXPECT_EQ(posterior.weights().size(), 3001);
    EXPECT_GT(result.force_sigma, 0);
    EXPECT_GT(posterior.fitted_noise(), 0);
    EXPECT_GT(posterior.fitted_prior(), 0);
}
} // namespace
