#include "source_io/module_parameter/md_restart_generation.h"
#include "source_md/module_otf/otf_checkpoint.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
using namespace ModuleMD::Otf;

TEST(OtfStore, PeriodicPermutationsRespectSpecies)
{
    TrainingStore store;
    store.set_species({2, 1});
    Label label;
    label.geometry = {5, 0, 0, 0, 5, 0, 0, 0, 5, 0.1, 0.2, 0.3, 0.7, 0.1, 0.5, 0.8, 0.1, 0.2};
    store.add(label);
    std::vector<double> permuted = label.geometry;
    std::swap_ranges(permuted.begin() + 9, permuted.begin() + 12, permuted.begin() + 12);
    permuted[9] += 2;
    EXPECT_TRUE(store.contains(permuted));
    std::swap_ranges(permuted.begin() + 9, permuted.begin() + 12, permuted.begin() + 15);
    EXPECT_FALSE(store.contains(permuted));
}

TEST(OtfStore, MatchesRoundedRestartLatticeAndPeriodicCoordinatesOnlyAtNumericalPrecision)
{
    TrainingStore store;
    store.set_species({2});
    Label original;
    original.geometry = {8, .3, 0, 0, 7, 0, 0, 0, 6, 0, .2, .3, .8, .1, .5};
    store.add(original);
    std::vector<double> rounded = original.geometry;
    rounded[0] += 1.4e-10;
    rounded[9] += 1.0 - 3.e-11;
    EXPECT_TRUE(store.contains(rounded));
    std::vector<double> displaced = rounded;
    displaced[12] += 3.e-8;
    EXPECT_FALSE(store.contains(displaced));
    rounded[0] += 1.e-6;
    EXPECT_FALSE(store.contains(rounded));
}

TEST(OtfStore, SignedZeroDedupAndArchiveRoundTrip)
{
    TrainingStore store;
    Label s;
    s.step = 2;
    s.geometry.resize(12, 0);
    s.values = {2, 3, 4, 5};
    store.add(s);
    s.geometry[2] = -0.0;
    EXPECT_TRUE(store.contains(s.geometry));
    std::stringstream stream;
    store.save(stream);
    TrainingStore copy;
    copy.restore(stream, 2, 1, 4);
    EXPECT_EQ(1, copy.size());
    EXPECT_TRUE(copy.contains(s.geometry));
    s.geometry[2] = 0.1;
    EXPECT_FALSE(copy.contains(s.geometry));
}

TEST(OtfCheckpoint, IncompleteGenerationDoesNotReplacePublishedOne)
{
    const std::string pattern = ::testing::TempDir() + "/otf-checkpoint-XXXXXX";
    std::vector<char> temp(pattern.begin(), pattern.end());
    temp.push_back('\0');
    ASSERT_NE(nullptr, ::mkdtemp(temp.data()));
    const std::string root = std::string(temp.data()) + "/";
    const std::string generation = new_generation(root);
    std::ofstream(generation + "STRU_restart") << "# MD step 5\n";
    std::ofstream(generation + "Restart_md.txt") << "4\n";
    std::ofstream(generation + "OTF_STATE") << "ABACUS_OTF 1 run-test 1234 4\n";
    EXPECT_THROW(publish_generation(root, generation, 3), std::runtime_error);
    publish_generation(root, generation, 4);
    const std::string incomplete = new_generation(root);
    EXPECT_THROW(publish_generation(root, incomplete, 4), std::runtime_error);
    EXPECT_EQ(generation, ModuleIO::MdRestart::resolve(root));
    std::ofstream(generation + "OTF_STATE", std::ios::app) << "corrupted";
    EXPECT_THROW(ModuleIO::MdRestart::resolve(root), std::runtime_error);

    for (const char *file : {"STRU_restart", "Restart_md.txt", "OTF_STATE", "otf.manifest"})
    {
        EXPECT_EQ(0, std::remove((generation + file).c_str()));
    }
    EXPECT_EQ(0, std::remove((root + "otf/CURRENT").c_str()));
    for (const std::string &dir : {incomplete, generation, root + "otf/checkpoints", root + "otf", root})
    {
        EXPECT_EQ(0, ::rmdir(dir.c_str()));
    }
}
} // namespace
