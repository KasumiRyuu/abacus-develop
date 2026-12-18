#include "source_io/module_parameter/md_parameter.h"
#include "source_md/module_otf/otf_model.h"
#include "source_md/module_otf/otf_sampling.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace
{
using namespace ModuleMD::Otf;

TEST(OtfPolicy, BayesianDecisionUsesStrictForceThresholds)
{
    MD_para md;
    Prediction p;
    EXPECT_EQ(Action::label, decide(md, p, false, false).action);
    EXPECT_EQ(Action::refit, decide(md, p, true, false).action);
    p.valid = true;
    p.force_sigma = md.md_otf_force_tol;
    EXPECT_EQ(Action::predict, decide(md, p, true, false).action);
    p.force_sigma *= 1.1;
    EXPECT_EQ(Action::label, decide(md, p, true, false).action);
    p.force_sigma = 2 * md.md_otf_force_tol;
    EXPECT_EQ(Action::label, decide(md, p, true, false).action);
    p.force_sigma = std::nextafter(p.force_sigma, 10.0);
    EXPECT_EQ(Action::refit, decide(md, p, true, false).action);
    p.force_sigma = 0;
    p.stress_sigma = 1e6;
    EXPECT_EQ(Action::predict, decide(md, p, true, false).action);
    EXPECT_EQ(Action::predict, decide(md, p, true, true).action);
    p.force_sigma = 1.1 * md.md_otf_force_tol;
    EXPECT_EQ(Action::refit, decide(md, p, true, true).action);
}

TEST(OtfSampling, PeriodicChecksPreserveTheModelAndSamplingInterval)
{
    MD_para md;
    md.md_otf_test_interval = 2;
    md.md_otf_interval = 10;
    Sampling gate(0.1);
    Prediction p;
    p.valid = true;
    p.force_sigma = 0.01;
    gate.accept(md, {Action::refit, "high", 3}, p, 0, true, true, 0.1);
    const Decision check = gate.decide_step(md, p, 0, true, false, 2);
    EXPECT_EQ(Action::check, check.action);
    gate.accept(md, check, p, 2, false, false, 0);
    EXPECT_EQ(1, gate.checks);
    EXPECT_EQ(1, gate.fits);
    EXPECT_EQ(0, gate.last_sample);
    std::stringstream saved;
    gate.save(saved);
    Sampling resumed(0.1);
    resumed.restore(saved, md, 2);
    EXPECT_STREQ("accepted", resumed.decide_step(md, p, 0, true, false, 3).reason);
    EXPECT_EQ(1, resumed.checks);
    p.force_sigma = 0.11;
    EXPECT_STREQ("validation-interval", resumed.decide_step(md, p, 0, true, false, 4).reason);
    EXPECT_STREQ("threshold", resumed.decide_step(md, p, 0, true, false, 10).reason);
}

TEST(OtfSampling, ZeroThresholdTriggersOnlyForPositiveUncertainty)
{
    MD_para md;
    Sampling policy(0);
    Prediction p;
    p.valid = true;
    EXPECT_EQ(Action::predict, policy.decide_step(md, p, 0, true, false, 1).action);
    std::stringstream out;
    policy.save(out);
    Sampling resumed(1);
    resumed.restore(out, md, 1);
    p.force_sigma = 1e-30;
    const Decision positive = resumed.decide_step(md, p, 0, true, false, 2);
    EXPECT_EQ(Action::refit, positive.action);
    EXPECT_TRUE(std::isinf(positive.ratio));
}

TEST(OtfSampling, IntervalStrongAndPostFitThresholdSurviveRestart)
{
    MD_para md;
    md.md_otf_adaptive = 1;
    md.md_otf_history = 3;
    md.md_otf_interval = 4;
    md.md_otf_margin = 0.25;
    Sampling s(1);
    Prediction p;
    p.valid = true;
    p.force_sigma = 1.5;
    for (int step = 0; step < 3; ++step)
    {
        s.accept(md, {Action::refit, "high", 3}, p, step, true, true, 0.4);
    }
    EXPECT_NEAR(s.force_threshold, 0.5, 1e-12);
    p.force_sigma = 0.7;
    EXPECT_STREQ("interval", s.decide_step(md, p, 0, true, false, 3).reason);
    EXPECT_STREQ("threshold", s.decide_step(md, p, 0, true, false, 6).reason);
    p.force_sigma = md.md_otf_high_factor * s.force_threshold;
    EXPECT_STREQ("interval", s.decide_step(md, p, 0, true, false, 3).reason);
    p.force_sigma = std::nextafter(p.force_sigma, std::numeric_limits<double>::infinity());
    EXPECT_STREQ("high", s.decide_step(md, p, 0, true, false, 3).reason);
    EXPECT_STREQ("high", s.decide_step(md, p, 0, true, true, 3).reason);
    std::stringstream out;
    s.save(out);
    Sampling resumed(0.1);
    resumed.restore(out, md, 2);
    EXPECT_EQ(s.force_threshold, resumed.force_threshold);
    EXPECT_EQ(s.last_sample, resumed.last_sample);
    EXPECT_EQ(s.strong, resumed.strong);
    EXPECT_EQ(s.fits, resumed.fits);
    EXPECT_EQ(s.decide_step(md, p, 0, true, false, 3).action, resumed.decide_step(md, p, 0, true, false, 3).action);
}

TEST(OtfSampling, RollingThresholdUsesRegressionOnFourHundredSteps)
{
    MD_para md;
    md.md_otf_history = 3;
    md.md_otf_adaptive = 2;
    Sampling s(8);
    Prediction p;
    p.valid = true;
    for (int i = 0; i < 402; ++i)
    {
        p.force_sigma = 1 + 0.001 * i;
        s.accept(md, {Action::predict, "accepted", 0}, p, i, i < 3, i < 3, p.force_sigma);
        if (i == 200)
        {
            EXPECT_EQ(s.force_threshold, 8);
        }
        if (i == 201)
        {
            EXPECT_NEAR(s.force_threshold, 1.101, 1e-12);
        }
    }
    EXPECT_NEAR(s.force_threshold, 1.301, 1e-12);
}

TEST(OtfSampling, RollingWindowTracksBothEvaluationsAtRefit)
{
    MD_para md;
    md.md_otf_history = 3;
    md.md_otf_adaptive = 2;
    Sampling policy(8);
    Prediction p;
    p.valid = true;
    p.force_sigma = 1;
    for (int step = 0; step <= 200; ++step)
    {
        policy.accept(md, {Action::predict, "accepted", 0}, p, step, step < 3, step < 3, 1);
    }
    EXPECT_DOUBLE_EQ(8, policy.force_threshold);
    // The 200th and 201st observations are the old/new force spread at the same MD step.
    policy.accept(md, {Action::refit, "high", 3}, p, 201, true, true, 2);
    const double mean = 202.0 / 201.0;
    const double slope = 1200.0 / (201.0 * (201.0 * 201.0 - 1));
    EXPECT_NEAR(mean - 0.5 * slope, policy.force_threshold, 1e-12);
}
TEST(OtfSampling, RejectsInvalidPredictionEvenInCooldown)
{
    const MD_para md;
    Sampling s(md.md_otf_force_tol);
    s.last_sample = 7;
    const Prediction p;
    EXPECT_EQ(Action::label, s.decide_step(md, p, 0, false, false, 8).action);
    EXPECT_EQ(Action::refit, s.decide_step(md, p, 0, true, false, 8).action);
}

TEST(OtfSampling, SpillingUsesItsOwnEstimate)
{
    MD_para md;
    md.md_otf_criterion = "spilling";
    Sampling s(0.1);
    Prediction p;
    p.valid = true;
    p.force_sigma = 10;
    EXPECT_EQ(Action::predict, s.decide_step(md, p, 0.05, true, false, 2).action);
    p.force_sigma = 0;
    EXPECT_EQ(Action::refit, s.decide_step(md, p, 0.25, true, false, 2).action);
}

TEST(OtfSampling, FinalNodeFlushesAnOrdinaryLabel)
{
    const MD_para md;
    Sampling s(0.1);
    Prediction p;
    p.valid = true;
    p.force_sigma = 0.12;
    EXPECT_EQ(Action::label, s.decide_step(md, p, 0, true, false, 1).action);
    EXPECT_EQ(Action::refit, s.decide_step(md, p, 0, true, true, 1).action);
}

TEST(OtfSampling, RandomIntervalIsReproducibleAcrossRestart)
{
    MD_para md;
    md.md_otf_random_interval = true;
    md.md_seed = 321;
    Sampling s(0.01);
    s.last_sample = 18;
    const int interval = s.interval(md);
    EXPECT_GE(interval, 1);
    EXPECT_LE(interval, md.md_otf_interval);
    std::stringstream stream;
    s.save(stream);
    Sampling restored(0);
    restored.restore(stream, md, 20);
    EXPECT_EQ(interval, restored.interval(md));
}

TEST(OtfSampling, CorruptStateCannotAdvanceSamplingClock)
{
    const MD_para md;
    Sampling s(0.01);
    s.last_sample = 20;
    std::stringstream stream;
    s.save(stream);
    Sampling restored(0);
    EXPECT_THROW(restored.restore(stream, md, 19), std::runtime_error);
}

} // namespace
