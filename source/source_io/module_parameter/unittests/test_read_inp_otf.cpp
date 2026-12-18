#include "source_io/module_parameter/parameter.h"
#include "source_io/module_parameter/read_input.h"

#include <cstdio>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

namespace
{
class OtfInput : public testing::Test
{
  protected:
    const std::string card = testing::TempDir() + "md_otf_input";
    const std::string saved = testing::TempDir() + "md_otf_roundtrip";
    const std::string md = "calculation md\nmd_type nve\nmd_tfirst 300\ncal_force 1\nmd_otf 1\n";
    Parameter param;

    void read(const std::string &settings)
    {
        std::ofstream out(card);
        out << "INPUT_PARAMETERS\n" << settings;
        out.close();
        ASSERT_TRUE(out.good());
        ModuleIO::ReadInput reader(0);
        reader.check_ntype_flag = false;
        reader.read_parameters(param, card);
    }

    void round_trip(Parameter &copy)
    {
        ModuleIO::ReadInput writer(0);
        writer.write_parameters(param, saved);
        ModuleIO::ReadInput reader(0);
        reader.check_ntype_flag = false;
        reader.read_parameters(copy, saved);
    }

    void TearDown() override
    {
        std::remove(card.c_str());
        std::remove(saved.c_str());
    }
};

TEST_F(OtfInput, DisabledByDefault)
{
    read("calculation scf\n");
    EXPECT_FALSE(param.mdp.md_otf);
    Parameter copy;
    ASSERT_NO_THROW(round_trip(copy));
    EXPECT_FALSE(copy.mdp.md_otf);
    EXPECT_TRUE(copy.mdp.md_otf_data.empty());
}

TEST_F(OtfInput, DefaultTrainingRequiresNoFilename)
{
    read(md);
    EXPECT_EQ("train", param.mdp.md_otf_mode);
    EXPECT_EQ("density", param.mdp.md_otf_descriptor);
    EXPECT_EQ("bayes", param.mdp.md_otf_criterion);
    EXPECT_DOUBLE_EQ(0.002, param.mdp.md_otf_force_tol);
    EXPECT_EQ(-1, param.mdp.md_otf_basis_limit);
    EXPECT_EQ(card, param.globalv.global_in_card);
    Parameter copy;
    ASSERT_NO_THROW(round_trip(copy));
    EXPECT_TRUE(copy.mdp.md_otf);
    EXPECT_TRUE(copy.mdp.md_otf_data.empty());
    EXPECT_EQ("density", copy.mdp.md_otf_descriptor);
}

TEST_F(OtfInput, ExplicitSettingsAndPathSurviveRoundTrip)
{
    read(md + "md_otf_force_tol 0.01\nmd_otf_basis_limit 3000\nmd_otf_data run_A/training.otf\n");
    Parameter copy;
    ASSERT_NO_THROW(round_trip(copy));
    EXPECT_EQ(3000, copy.mdp.md_otf_basis_limit);
    EXPECT_DOUBLE_EQ(0.01, copy.mdp.md_otf_force_tol);
    EXPECT_EQ("run_A/training.otf", copy.mdp.md_otf_data);
}

TEST_F(OtfInput, LinearLegacyCardSelectsSnap)
{
    read(md + "md_otf_basis_limit 0\n");
    EXPECT_EQ("snap", param.mdp.md_otf_descriptor);
}

TEST_F(OtfInput, ExplicitDensityCannotUseLinearBasis)
{
    EXPECT_THROW(read(md + "md_otf_descriptor density\nmd_otf_basis_limit 0\n"), std::runtime_error);
}

TEST_F(OtfInput, SpillingSelectsConstantDimensionlessThreshold)
{
    read(md + "md_otf_criterion spilling\n");
    EXPECT_EQ(0, param.mdp.md_otf_adaptive);
    EXPECT_DOUBLE_EQ(0.02, param.mdp.md_otf_force_tol);
}

TEST_F(OtfInput, OfflineRefitRequiresTrainingFile)
{
    EXPECT_THROW(read("calculation scf\nmd_otf 1\nmd_otf_mode refit\n"), std::runtime_error);
}
} // namespace
