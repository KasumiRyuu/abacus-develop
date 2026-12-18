#include "source_io/module_parameter/md_parameter.h"
#include "source_md/module_otf/otf_density.h"
#include "source_md/module_otf/otf_features.h"
#include "source_md/module_otf/otf_fit.h"

#include <algorithm>
#include <gtest/gtest.h>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace
{
using namespace ModuleMD::Otf;

// Four inequivalent sites in a skew cell. Lattice vectors are in angstrom.
std::vector<double> geometry()
{
    return {
        8.4, 0, 0, 0.2, 8.5, 0, 0.1, 0.3, 8.6, 0.15, 0.20, 0.38, 0.44, 0.21, 0.44, 0.52, 0.47, 0.43, 0.62, 0.56, 0.75};
}

TEST(OtfCellFeatures, SpeciesResolveBothDensityChannels)
{
    const MD_para md;
    const Features si({"Si"}, md);
    const Features sio({"Si", "O"}, md);
    EXPECT_EQ(125, DensityDescriptor::width(1));
    EXPECT_EQ(126, si.columns());
    EXPECT_EQ(2 * (12 + 2 * 113), DensityDescriptor::width(2));
    EXPECT_EQ(1 + 2 * DensityDescriptor::width(2), sio.columns());
}

TEST(OtfCellFeatures, StressAddsExactlySixRows)
{
    const MD_para md;
    const Features f({"Si"}, md);
    const Design forces = f.evaluate(geometry(), {4}, false);
    const Design full = f.evaluate(geometry(), {4}, true);
    ASSERT_EQ(13, forces.rows);
    ASSERT_EQ(forces.rows + 6, full.rows);
    EXPECT_TRUE(std::equal(forces.values.begin(), forces.values.end(), full.values.begin()));
    ASSERT_EQ(4u, full.environments.size());
    EXPECT_EQ(125u, full.environments[0].values.size());
}

TEST(OtfCellFeatures, PeriodicTranslationPreservesForcesAndStress)
{
    const MD_para md;
    const Features f({"Si"}, md);
    std::vector<double> g = geometry();
    const Design before = f.evaluate(g, {4}, true);
    for (int i = 9; i < 21; i += 3)
    {
        g[i] += 0.5;
        if (g[i] >= 1)
        {
            g[i] -= 1;
        }
    }
    const Design after = f.evaluate(g, {4}, true);
    ASSERT_EQ(before.values.size(), after.values.size());
    for (std::size_t i = 0; i < before.values.size(); ++i)
    {
        EXPECT_NEAR(before.values[i], after.values[i], 1e-10);
    }
}

TEST(OtfCellFeatures, PermutationExchangesOnlyTheTwoForceBlocks)
{
    const MD_para md;
    const Features f({"Si"}, md);
    std::vector<double> g = geometry();
    const Design before = f.evaluate(g, {4}, true);
    std::swap_ranges(g.begin() + 9, g.begin() + 12, g.begin() + 12);
    const Design after = f.evaluate(g, {4}, true);
    for (int i = 0; i < before.rows; ++i)
    {
        int mapped = i;
        if (i >= 1 && i <= 6)
        {
            mapped = i <= 3 ? i + 3 : i - 3;
        }
        for (int j = 0; j < before.columns; ++j)
        {
            EXPECT_NEAR(before.row(i)[j], after.row(mapped)[j], 1e-10);
        }
    }
}

TEST(OtfCellFeatures, RejectsInvalidSpeciesBeforePopulatingTheCell)
{
    const MD_para md;
    const Features f({"Si", "O"}, md);
    EXPECT_THROW(f.evaluate(geometry(), {4}, false), std::invalid_argument);
    EXPECT_THROW(f.evaluate(geometry(), {-1, 5}, false), std::invalid_argument);
    EXPECT_THROW(f.evaluate(geometry(), {4, 0}, false), std::invalid_argument);
    EXPECT_THROW(f.evaluate(geometry(), {std::numeric_limits<int>::max(), 1}, false), std::invalid_argument);
}

TEST(OtfCellFeatures, RejectsMissingNonfiniteAndSingularGeometry)
{
    const MD_para md;
    const Features f({"Si"}, md);
    std::vector<double> g = geometry();
    g[0] = 0;
    EXPECT_THROW(f.evaluate(g, {4}, false), std::invalid_argument);
    g[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(f.evaluate(g, {4}, false), std::invalid_argument);
    g = geometry();
    g.pop_back();
    EXPECT_THROW(f.evaluate(g, {4}, false), std::invalid_argument);
}

TEST(OtfFit, AutomaticCapacityUsesLargestSpeciesAndStepBudget)
{
    MD_para md;
    md.md_nstep = 24;
    Fit fit(md, 126);
    fit.initialize_limit({5, 2});
    EXPECT_EQ(120, fit.limit());
    fit.initialize_limit({8, 3});
    EXPECT_EQ(120, fit.limit());
}

TEST(OtfFit, ShortRunReservesTwoBatches)
{
    MD_para md;
    md.md_nstep = 1;
    md.md_otf_batch = 8;
    Fit fit(md, 126);
    fit.initialize_limit({4});
    EXPECT_EQ(64, fit.limit());
}

TEST(OtfFit, UserCapacityCanExceedAutomaticCeiling)
{
    MD_para md;
    md.md_nstep = 10000;
    Fit bounded(md, 126);
    bounded.initialize_limit({64});
    EXPECT_EQ(1500, bounded.limit());
    md.md_otf_basis_limit = 3000;
    Fit expanded(md, 126);
    expanded.initialize_limit({64});
    EXPECT_EQ(3000, expanded.limit());
}

TEST(OtfFit, EmptySpeciesCannotInitializeCapacity)
{
    const MD_para md;
    Fit fit(md, 126);
    EXPECT_THROW(fit.initialize_limit({}), std::invalid_argument);
    EXPECT_THROW(fit.initialize_limit({-1}), std::invalid_argument);
    EXPECT_EQ(-1, fit.limit());
}

class OtfJointFit : public ::testing::Test
{
  protected:
    MD_para md;
    Database db;
    Label frame;

    void SetUp() override
    {
        md.md_otf_prior = 1;
        md.md_otf_energy_scale = 1;
        md.md_otf_force_scale = 1;
        db.elements = {"Si"};
        db.counts = {4};
        db.labels.set_species(db.counts);
        frame.step = 0;
        frame.geometry = geometry();
        frame.values = {-8., 0.2, 0.4, -0.1, -0.4, 0.3, 0.8, 0.3, -0.2, -0.8, -0.1, -0.5, 0.1};
        db.labels.add(frame);
    }
};

TEST_F(OtfJointFit, FailedLabelNeverEntersPendingSet)
{
    const Features f(db.elements, md);
    const Design raw = f.evaluate(frame.geometry, db.counts, false);
    Fit fit(md, f.columns());
    EXPECT_THROW(fit.observe(raw, {}, Prediction{}, 0), std::invalid_argument);
    frame.values[3] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(fit.observe(raw, frame.values, Prediction{}, 0), std::invalid_argument);
    EXPECT_EQ(0, fit.model().pending());
    EXPECT_EQ(0, fit.model().samples());
    EXPECT_EQ(0, fit.references());
}

TEST_F(OtfJointFit, ObservationIsInvisibleUntilCommit)
{
    const Features f(db.elements, md);
    const Design raw = f.evaluate(frame.geometry, db.counts, false);
    Fit fit(md, f.columns());
    fit.observe(raw, frame.values, Prediction{}, 0);
    EXPECT_FALSE(fit.available());
    EXPECT_EQ(1, fit.model().pending());
    fit.commit(f, db, raw);
    ASSERT_TRUE(fit.available());
    EXPECT_EQ(1, fit.model().version());
    const Prediction old = fit.predict(raw);
    ASSERT_TRUE(old.valid);
    frame.step = 1;
    frame.geometry[9] += 0.01;
    frame.values[1] += 0.1;
    const Design next = f.evaluate(frame.geometry, db.counts, false);
    fit.observe(next, frame.values, fit.predict(next), 0);
    db.labels.add(frame);
    EXPECT_EQ(old.values, fit.predict(raw).values);
    EXPECT_DOUBLE_EQ(old.force_sigma, fit.predict(raw).force_sigma);
    fit.commit(f, db, next);
    EXPECT_EQ(2, fit.model().version());
    EXPECT_EQ(0, fit.model().pending());
    EXPECT_NE(old.values, fit.predict(raw).values);
    fit.commit(f, db, next);
    EXPECT_EQ(2, fit.model().version());
}

TEST_F(OtfJointFit, DeferredTrainingRetainsTheOnlyLabel)
{
    md.md_otf_basis_min = 5;
    const Features f(db.elements, md);
    const Design raw = f.evaluate(frame.geometry, db.counts, false);
    Fit fit(md, f.columns());
    fit.observe(raw, frame.values, Prediction{}, 0);
    fit.commit(f, db, raw);
    EXPECT_FALSE(fit.available());
    EXPECT_STREQ("local-references", fit.deferred_reason());
    EXPECT_EQ(1, fit.model().pending());
    EXPECT_EQ(1, db.labels.size());
}

TEST_F(OtfJointFit, RestoredModelPreservesUncertaintyAndLocalBasis)
{
    const Features f(db.elements, md);
    const Design raw = f.evaluate(frame.geometry, db.counts, false);
    Fit fit(md, f.columns());
    fit.refit(f, db);
    ASSERT_TRUE(fit.available());
    std::stringstream state;
    state << std::setprecision(17);
    fit.save(state);
    Fit restored(md, f.columns());
    restored.restore(state, 1, false);
    ASSERT_TRUE(restored.available());
    EXPECT_EQ(fit.limit(), restored.limit());
    EXPECT_EQ(fit.references(), restored.references());
    const Prediction expected = fit.predict(raw);
    const Prediction actual = restored.predict(raw);
    ASSERT_TRUE(actual.valid);
    EXPECT_EQ(expected.values, actual.values);
    EXPECT_EQ(expected.atom_force_sigma, actual.atom_force_sigma);
}

TEST_F(OtfJointFit, RefusesIncompatibleOrTruncatedState)
{
    const Features f(db.elements, md);
    Fit fit(md, f.columns());
    std::istringstream mismatched("FIT5 40 0 0\n");
    std::istringstream truncated("FIT_DENSITY1 40 0 1\n");
    EXPECT_THROW(fit.restore(mismatched, 1, false), std::runtime_error);
    EXPECT_THROW(fit.restore(truncated, 1, false), std::runtime_error);
    EXPECT_FALSE(fit.available());
}
} // namespace
