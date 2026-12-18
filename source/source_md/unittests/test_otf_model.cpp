#include "source_io/module_parameter/md_parameter.h"
#include "source_md/module_otf/otf_checkpoint.h"
#include "source_md/module_otf/otf_model.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace ModuleMD::Otf;

TEST(OtfPosterior, ExactJointFitAndPendingRestart)
{
    MD_para md;
    md.md_otf_prior = 1;
    md.md_otf_force_scale = 1;
    md.md_otf_energy_scale = 1;
    Posterior model(2, md);
    Design train(1, 2, false);
    Design query(1, 2, false);
    train.values = {0, 0, 1, 0, 1, 1, 0, 1};
    query.values = {0, 0, 1, -1, 0, 0, 0, 0};
    model.observe(train, {7, 2, 3, 1});
    EXPECT_EQ(0, model.version());
    model.commit(train);
    const Prediction p = model.predict(query);
    ASSERT_TRUE(p.valid);
    EXPECT_NEAR(7, p.values[0], 1e-13);
    EXPECT_NEAR(0.5, p.values[1], 1e-13);
    EXPECT_NEAR(1, p.force_sigma, 1e-13);
    model.observe(train, {7, 2, 3, 1});
    EXPECT_EQ(1, model.pending());
    EXPECT_EQ(p.values, model.predict(query).values);
    std::stringstream state;
    model.save(state);
    Posterior restored(2, md);
    restored.restore(state);
    EXPECT_EQ(1, restored.pending());
    EXPECT_EQ(p.values, restored.predict(query).values);
    model.commit(train);
    restored.commit(train);
    EXPECT_EQ(model.predict(query).values, restored.predict(query).values);
    Posterior batch(2, md);
    batch.observe(train, {7, 2, 3, 1});
    batch.observe(train, {7, 2, 3, 1});
    batch.commit(train);
    EXPECT_EQ(batch.predict(query).values, model.predict(query).values);
    EXPECT_NEAR(batch.predict(query).force_sigma, model.predict(query).force_sigma, 1e-13);
    EXPECT_THROW(model.observe(train, {7, 1}), std::invalid_argument);
    EXPECT_NO_THROW((Design(1, 3001, false)));
    EXPECT_THROW((Design(1, std::numeric_limits<int>::max(), false)), std::invalid_argument);
}

TEST(OtfPosterior, JointEvidenceMatchesRankOneMarginalLikelihood)
{
    MD_para md;
    md.md_otf_force_scale = 1;
    Posterior model(1, md);
    Posterior fast(1, md);
    LeastSquares batch;
    Design d(1, 1, false);
    d.row(1)[0] = 1;
    for (int i = 0; i < 2; ++i)
    {
        const std::vector<double> y{0, 3.0 + 2 * i, 0, 0};
        model.observe(d, y);
        fast.observe(d, y, &batch);
    }
    model.commit(d);
    fast.commit_svd(batch, d, 1);
    // Along the design direction the squared response is 32. In the seven
    // orthogonal directions the squared residual is 2. The two independent
    // Gaussian variances are 1/beta + 2/alpha and 1/beta respectively.
    EXPECT_NEAR(model.fitted_noise(), 3.5, 1.e-3);
    EXPECT_NEAR(model.fitted_prior(), 7.0 / 111.0, 1.e-4);
    const double precision = 2 * model.fitted_noise() + model.fitted_prior();
    EXPECT_NEAR(model.weights()[0], 8 * model.fitted_noise() / precision, 1.e-12);
    EXPECT_NEAR(model.predict(d).force_sigma, 1.0 / std::sqrt(precision), 1.e-12);
    EXPECT_EQ(model.predict(d).atom_force_sigma.at(0), model.predict(d).force_sigma);
    EXPECT_NEAR(fast.weights()[0], model.weights()[0], 1.e-12);
    const double previous = model.fitted_prior();
    model.observe(d, {0, 8, 0, 0});
    EXPECT_EQ(previous, model.fitted_prior());
    std::stringstream state;
    model.save(state);
    Posterior resumed(1, md);
    resumed.restore(state);
    model.commit(d);
    resumed.commit(d);
    EXPECT_EQ(model.weights(), resumed.weights());
    EXPECT_EQ(model.fitted_prior(), resumed.fitted_prior());
    EXPECT_EQ(model.fitted_noise(), resumed.fitted_noise());
    EXPECT_LT(model.fitted_prior(), previous);
}

TEST(OtfPosterior, ComponentWeightsUsePopulationSpreadOfActiveLabels)
{
    MD_para md;
    const std::vector<double> a{2, 3, 4, -1, 0.001, 0.01, 0, 0, 0, 0};
    const std::vector<double> b{6, 7, 4, 5, 0.003, 0.01, 0, 0, 0, 0};
    std::vector<Label> records(3);
    records[0].values = std::vector<double>(10, 1000);
    records[1].values = a;
    records[2].values = b;
    Design d(1, 1, true);
    std::fill(d.values.begin(), d.values.end(), 1);
    Posterior model(1, md);
    model.configure_weights(records, 1, 1, true);
    LeastSquares batch;
    model.observe(d, a, &batch);
    EXPECT_DOUBLE_EQ(model.offset(), 4);
    EXPECT_NEAR(batch.targets[0], -1, 1.e-12);
    EXPECT_NEAR(batch.targets[1], 1.5, 1.e-12);
    EXPECT_NEAR(batch.targets[2], 80, 1.e-12);
    EXPECT_NEAR(batch.targets[3], -1.0 / 3, 1.e-12);
    EXPECT_NEAR(batch.targets[4], 1, 1.e-12);
    EXPECT_NEAR(batch.targets[5], 0.01 * 1602.176634 / 5, 1.e-12);
    EXPECT_NEAR(batch.rows[4], 1000, 1.e-10);
    EXPECT_THROW(model.configure_weights(records, 0, 1, true), std::invalid_argument);
    md.md_otf_energy_weight = 2;
    md.md_otf_force_weight = 3;
    md.md_otf_stress_weight = 4;
    Posterior relative(1, md);
    relative.configure_weights(records, 1, 1, true);
    LeastSquares weighted;
    relative.observe(d, a, &weighted);
    EXPECT_NEAR(weighted.targets[0], -2, 1.e-12);
    EXPECT_NEAR(weighted.targets[1], 4.5, 1.e-12);
    EXPECT_NEAR(weighted.targets[2], 80, 1.e-12); // Constant y force uses the physical fallback.
    EXPECT_NEAR(weighted.targets[4], 4, 1.e-12);
    EXPECT_NEAR(weighted.rows[4], 4000, 1.e-10);
    md.md_otf_force_weight = 1;
    md.md_otf_force_scale = 0.2;
    Posterior fixed(1, md);
    fixed.configure_weights(records, 1, 1, true);
    LeastSquares absolute;
    fixed.observe(d, a, &absolute);
    EXPECT_DOUBLE_EQ(absolute.targets[1], 15);
    EXPECT_DOUBLE_EQ(absolute.targets[2], 20);
}

TEST(OtfPosterior, LegacyFixedPriorAndUnobservedDirections)
{
    MD_para md;
    Posterior old(1, md);
    std::stringstream legacy("1 0 0 0 0\n1\n1\n1\n0\n0\n\n0\n\n");
    old.restore(legacy);
    EXPECT_EQ(1, old.prior_setting());
    Design d(1, 1, false);
    old.observe(d, {0, 0, 0, 0});
    old.commit(d);
    Posterior cold(1, md);
    cold.observe(d, {0, 0, 0, 0});
    EXPECT_THROW(cold.commit(d), UnusableFit);
    EXPECT_EQ(cold.version(), 0);
    EXPECT_EQ(cold.pending(), 1);
    d.row(1)[0] = 1;
    EXPECT_DOUBLE_EQ(old.predict(d).force_sigma, 1);
}

TEST(OtfPosterior, ExcessiveRegularizationAndIterationLimitRejectCandidate)
{
    MD_para md;
    md.md_otf_force_scale = 1;
    Design d(1, 1, false);
    d.row(1)[0] = 1;
    for (double signal : {1.e-7, 0.35})
    {
        Posterior model(1, md);
        model.observe(d, {0, signal - 1, 0, 0});
        model.observe(d, {0, signal + 1, 0, 0});
        try
        {
            model.commit(d);
            FAIL() << "An unidentifiable Bayesian model was published";
        }
        catch (const UnusableFit &error)
        {
            const std::string reason = signal < 0.1 ? "excessive regularization" : "50 iterations";
            EXPECT_NE(std::string(error.what()).find(reason), std::string::npos);
        }
        EXPECT_EQ(model.version(), 0);
        EXPECT_EQ(model.pending(), 2);
        EXPECT_TRUE(model.weights().empty());
    }
}

TEST(OtfPosterior, DirectSvdMatchesWeightedJointFitWithDependentColumns)
{
    MD_para md;
    md.md_otf_prior = 0.005;
    Design d(1, 2, true);
    for (int i = 0; i < d.rows; ++i)
    {
        d.row(i)[0] = 0.1 * i;
        d.row(i)[1] = 0.1 * i + 1.e-10;
    }
    std::vector<double> labels(d.rows, 0.25);
    Posterior bayes(2, md);
    Posterior fast(2, md);
    LeastSquares batch;
    for (int i = 0; i < 2; ++i)
    {
        labels[0] = -2.0 + 0.1 * i;
        bayes.observe(d, labels);
        fast.observe(d, labels, &batch);
    }
    fast.commit_svd(batch, d, 1);
    bayes.commit(d);
    EXPECT_NEAR(bayes.mean_energy(d), fast.mean_energy(d), 1e-10);
    for (int j = 0; j < 2; ++j)
    {
        EXPECT_NEAR(bayes.weights()[j], fast.weights()[j], 1e-8);
    }
    EXPECT_THROW(fast.predict(d), std::logic_error);
}

TEST(OtfPosterior, InvalidCandidateAndExtremeReferencePreserveCommittedVersion)
{
    MD_para md;
    Posterior p(2, md);
    Design d(1, 2, false);
    d.values = {1, 0, 0, 1, 0, 0, 0, 0};
    p.observe(d, {2, 1, 0, 0});
    p.commit(d);
    p.observe(d, {2, 1, 0, 0});
    const Prediction before = p.predict(d);
    Design bad = d;
    bad.row(1)[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(p.commit(bad), std::runtime_error);
    EXPECT_EQ(p.version(), 1);
    EXPECT_EQ(p.pending(), 1);
    EXPECT_EQ(before.values, p.predict(d).values);
    bad.row(1)[0] = 1e155;
    std::stringstream saved;
    std::stringstream after;
    p.save(saved);
    EXPECT_THROW(p.observe(bad, {2, 1, 0, 0}), std::runtime_error);
    p.save(after);
    EXPECT_EQ(saved.str(), after.str());
    p.commit(d);
    EXPECT_EQ(p.version(), 2);
}
} // namespace
