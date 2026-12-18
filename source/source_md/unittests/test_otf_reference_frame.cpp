#include "source_md/module_otf/otf_reference_frame.h"

#include "source_base/constants.h"
#include "source_base/matrix.h"
#include "source_base/module_parallel/para_world.h"
#include "source_cell/unitcell.h"
#include "source_esolver/esolver.h"
#include "source_io/module_parameter/parameter.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

class TestParameters
{
  public:
    static Input_para &input(Parameter &p) { return p.input; }
};

namespace
{
using namespace ModuleMD::Otf;

TEST(OtfUnits, ConvertsEnergyAndForceWithSeparateFactors)
{
    Parameter p;
    TestParameters::input(p).cal_stress = false;
    const std::vector<double> native = {-1, 2, 0, -1};
    const std::vector<double> y = training_units(native, 1, p);
    ASSERT_EQ(4u, y.size());
    EXPECT_DOUBLE_EQ(-ModuleBase::Ry_to_eV, y[0]);
    EXPECT_DOUBLE_EQ(2 * ModuleBase::Ry_to_eV / ModuleBase::BOHR_TO_A, y[1]);
    EXPECT_DOUBLE_EQ(0, y[2]);
    EXPECT_DOUBLE_EQ(-ModuleBase::Ry_to_eV / ModuleBase::BOHR_TO_A, y[3]);
    const std::vector<double> restored = solver_units(y, 1, p);
    for (std::size_t i = 0; i < native.size(); ++i)
    {
        EXPECT_DOUBLE_EQ(native[i], restored[i]);
    }
}

TEST(OtfUnits, ExternalPressureOffsetsOnlyDiagonalLabels)
{
    Parameter p;
    Input_para &input = TestParameters::input(p);
    input.cal_stress = true;
    input.press1 = 10;
    input.press2 = -3;
    input.press3 = 5;
    const std::vector<double> native(13, 0.);
    const std::vector<double> y = training_units(native, 1, p);
    const double kbar_to_ev = 1e-22 * ModuleBase::Ry_to_eV / ModuleBase::RYDBERG_SI;
    ASSERT_EQ(10u, y.size());
    EXPECT_NEAR(10 * kbar_to_ev, y[4], 1e-8);
    EXPECT_NEAR(-3 * kbar_to_ev, y[5], 1e-8);
    EXPECT_NEAR(5 * kbar_to_ev, y[6], 1e-8);
    EXPECT_EQ(0, y[7]);
    EXPECT_EQ(0, y[8]);
    EXPECT_EQ(0, y[9]);
    for (double x : solver_units(y, 1, p))
    {
        EXPECT_NEAR(0, x, 1e-15);
    }
}

TEST(OtfUnits, SymmetrizesOffDiagonalComponentsInVoigtOrder)
{
    Parameter p;
    TestParameters::input(p).cal_stress = true;
    const std::vector<double> native = {-2, 1, 2, 3, 1, 2, 4, 6, 5, 8, 10, 12, 9};
    const std::vector<double> y = training_units(native, 1, p);
    const double unit = ModuleBase::Ry_to_eV / std::pow(ModuleBase::BOHR_TO_A, 3);
    ASSERT_EQ(10u, y.size());
    EXPECT_DOUBLE_EQ(10 * unit, y[7]);
    EXPECT_DOUBLE_EQ(7 * unit, y[8]);
    EXPECT_DOUBLE_EQ(4 * unit, y[9]);
    const std::vector<double> restored = solver_units(y, 1, p);
    ASSERT_EQ(13u, restored.size());
    EXPECT_DOUBLE_EQ(restored[5], restored[7]);
    EXPECT_DOUBLE_EQ(restored[6], restored[10]);
    EXPECT_DOUBLE_EQ(restored[9], restored[11]);
}

TEST(OtfUnits, MissingStressCannotBecomeAZeroLabel)
{
    Parameter p;
    TestParameters::input(p).cal_stress = true;
    EXPECT_THROW(training_units({0, 0, 0, 0}, 1, p), std::out_of_range);
    EXPECT_THROW(solver_units({0, 0, 0, 0}, 1, p), std::out_of_range);
}

class FrameSolver : public ModuleESolver::ESolver
{
  public:
    int step = -1;
    int force_calls = 0;
    int stress_calls = 0;
    double energy = -3;
    double force = 0.25;
    bool fail_stress = false;

    void before_all_runners(BaseCell &, const Input_para &) override {}
    void after_all_runners(BaseCell &) override {}
    void runner(BaseCell &, int index) override { step = index; }
    double cal_energy() override { return energy; }
    void cal_force(BaseCell &, ModuleBase::matrix &f) override
    {
        ++force_calls;
        f.zero_out();
        f(0, 1) = force;
    }
    void cal_stress(BaseCell &, ModuleBase::matrix &s) override
    {
        ++stress_calls;
        if (fail_stress)
        {
            throw std::runtime_error("Stress unavailable");
        }
        s.zero_out();
        s(1, 1) = 0.5;
    }
};

class OtfFrame : public ::testing::Test
{
  protected:
    UnitCell cell;
    FrameSolver solver;
    const Parallel::ParaWorld world = Parallel::ParaWorld::serial("otf");
    void SetUp() override { cell.nat = 1; }
};

TEST_F(OtfFrame, ForwardsIonicIndexAndSkipsDisabledStress)
{
    const std::vector<double> y = reference(solver, cell, world, 4, false);
    EXPECT_EQ(4, solver.step);
    EXPECT_EQ(1, solver.force_calls);
    EXPECT_EQ(0, solver.stress_calls);
    EXPECT_EQ((std::vector<double>{-3, 0, 0.25, 0}), y);
}

TEST_F(OtfFrame, CollectsNineStressComponents)
{
    const std::vector<double> y = reference(solver, cell, world, 0, true);
    ASSERT_EQ(13u, y.size());
    EXPECT_EQ(1, solver.stress_calls);
    EXPECT_DOUBLE_EQ(0.5, y[8]);
}

TEST_F(OtfFrame, RejectsUnconvergedScfBeforeReadingForces)
{
    solver.conv_esolver = false;
    EXPECT_THROW(reference(solver, cell, world, 0, true), std::runtime_error);
    EXPECT_EQ(0, solver.force_calls);
    EXPECT_EQ(0, solver.stress_calls);
}

TEST_F(OtfFrame, RejectsNonfiniteEnergy)
{
    solver.energy = std::numeric_limits<double>::infinity();
    EXPECT_THROW(reference(solver, cell, world, 0, false), std::runtime_error);
}

TEST_F(OtfFrame, RejectsNonfiniteForce)
{
    solver.force = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(reference(solver, cell, world, 0, true), std::runtime_error);
}

TEST_F(OtfFrame, StressFailureRejectsTheEntireReference)
{
    solver.fail_stress = true;
    EXPECT_THROW(reference(solver, cell, world, 0, true), std::runtime_error);
    EXPECT_EQ(1, solver.force_calls);
    EXPECT_EQ(1, solver.stress_calls);
}
} // namespace
