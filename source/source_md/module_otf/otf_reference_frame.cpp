#include "otf_reference_frame.h"

#include "otf_features.h"
#include "otf_model.h"
#include "source_base/constants.h"
#include "source_base/module_parallel/para_mpi_func.h"
#include "source_cell/mdcell.h"
#include "source_esolver/esolver.h"
#include "source_io/module_parameter/md_restart_generation.h"
#include "source_io/module_parameter/parameter.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ModuleMD
{
namespace Otf
{
namespace
{
const double ry = ModuleBase::Ry_to_eV;
const double bohr = ModuleBase::BOHR_TO_A;
const double pressure_unit = ModuleBase::RYDBERG_SI / std::pow(ModuleBase::BOHR_RADIUS_SI, 3) * 1.e-8;
std::string input_path(const std::string &dir, const std::string &name)
{
    if (name.empty() || name.front() == '/' || dir.empty())
    {
        return name;
    }
    return dir + (dir.back() == '/' ? "" : "/") + name;
}
} // namespace

std::vector<double> geometry(const UnitCell &cell)
{
    std::vector<double> g;
    g.reserve(9 + 3 * cell.nat);
    const ModuleBase::Matrix3 &h = cell.latvec;
    for (double x : {h.e11, h.e12, h.e13, h.e21, h.e22, h.e23, h.e31, h.e32, h.e33})
    {
        g.push_back(x * cell.lat0 * bohr);
    }
    for (int t = 0; t < cell.ntype; ++t)
    {
        for (int i = 0; i < cell.atoms[t].na; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                const double x = cell.atoms[t].taud[i][j];
                g.push_back(x - std::floor(x));
            }
        }
    }
    if (!finite_values(g) || !(cell.omega > 0))
    {
        throw std::runtime_error("Invalid OTF geometry");
    }
    return g;
}

enum class SignatureScope
{
    trajectory,
    electronic,
    recovery
};

static std::uint64_t input_digest(const Parameter &p, const UnitCell &cell, SignatureScope scope)
{
    // Canonical INPUT also captures less common electronic settings. Ignore
    // job destinations, output cadence, and the propagation/restart endpoint.
    static const std::set<std::string> transport = {"input_parameters", "suffix", "read_file_dir", "stru_file",
        "pseudo_dir", "orbital_dir", "kpoint_file", "md_restart", "md_nstep", "md_restartfreq", "init_vel",
        "out_alllog"};
    std::map<std::string, std::string> settings;
    std::ifstream in(p.globalv.global_in_card);
    if (!in)
    {
        throw std::runtime_error("Cannot fingerprint " + p.globalv.global_in_card);
    }
    std::string line;
    while (std::getline(in, line))
    {
        const std::string::size_type pos = line.find_first_of("#!");
        std::istringstream fields(line.substr(0, pos));
        std::string key;
        std::string word;
        if (!(fields >> key))
        {
            continue;
        }
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return std::tolower(c); });
        const bool ionic = key.compare(0, 3, "md_") == 0 || key.compare(0, 6, "relax_") == 0 || key == "calculation" ||
                           key == "cal_force" || key == "cal_stress" || key == "force_thr" || key == "force_thr_ev" ||
                           key == "stress_thr" || key == "press1" || key == "press2" || key == "press3";
        if (transport.count(key) || key.compare(0, 4, "out_") == 0 || (scope == SignatureScope::electronic && ionic) ||
            (scope == SignatureScope::recovery && (key == "scf_nmax" || key == "md_otf_scf_retry")))
        {
            continue;
        }
        while (fields >> word)
        {
            settings[key] += " " + word;
        }
    }
    // Use the resolved descriptor so implicit and explicit defaults have the same restart identity.
    // Historical SNAP digests omitted this key. DFT labels can be shared by both descriptors.
    settings.erase("md_otf_descriptor");
    if (scope != SignatureScope::electronic && p.mdp.md_otf_descriptor == "density")
    {
        settings["md_otf_descriptor"] = " density-v1";
    }
    std::ostringstream s;
    s << std::setprecision(17) << "linear-SNAP/1 ";
    for (const std::pair<const std::string, std::string> &kv : settings)
    {
        s << kv.first << kv.second << '\n';
    }
    for (int t = 0; t < cell.ntype; ++t)
    {
        s << cell.atoms[t].label << ' ' << cell.atoms[t].na << ' ' << cell.atoms[t].mass << ' '
          << ModuleIO::MdRestart::file_digest(input_path(p.inp.pseudo_dir, cell.pseudo_fn.at(t))) << ' ';
        if (p.inp.basis_type == "lcao")
        {
            s << ModuleIO::MdRestart::file_digest(input_path(p.inp.orbital_dir, cell.orbital_fn.at(t))) << ' ';
        }
        for (int i = 0; i < cell.atoms[t].na; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                s << cell.atoms[t].mbl[i][j] << ' ';
            }
        }
    }
    if (std::ifstream(p.inp.kpoint_file).good())
    {
        s << ModuleIO::MdRestart::file_digest(p.inp.kpoint_file);
    }
    const std::string bytes = s.str();
    return ModuleIO::MdRestart::digest(bytes.data(), bytes.size(), ModuleIO::MdRestart::fnv_offset_basis);
}

std::uint64_t fingerprint(const Parameter &p, const UnitCell &cell)
{
    return input_digest(p, cell, SignatureScope::trajectory);
}
std::uint64_t electronic_signature(const Parameter &p, const UnitCell &cell)
{
    return input_digest(p, cell, SignatureScope::electronic);
}

std::uint64_t recovery_fingerprint(const Parameter &p, const UnitCell &cell)
{
    return input_digest(p, cell, SignatureScope::recovery);
}

std::vector<double> reference(
    ModuleESolver::ESolver &solver,
    UnitCell &c,
    const Parallel::ParaWorld &world,
    int local,
    bool stress)
{
    int ok = 1;
    try
    {
        solver.runner(c, local);
        ok = solver.conv_esolver;
    }
    catch (const std::exception &)
    {
        ok = 0;
    }
    Parallel::reduce_min(ok, world);
    if (!ok)
    {
        throw std::runtime_error("OTF reference SCF did not converge; last complete checkpoint retained");
    }
    double e = 0;
    ModuleBase::matrix f(c.nat, 3);
    ModuleBase::matrix s(3, 3);
    try
    {
        e = solver.cal_energy();
    }
    catch (const std::exception &)
    {
        ok = 0;
    }
    Parallel::reduce_min(ok, world);
    if (!ok)
    {
        throw std::runtime_error("Invalid OTF reference energy");
    }
    try
    {
        solver.cal_force(c, f);
    }
    catch (const std::exception &)
    {
        ok = 0;
    }
    Parallel::reduce_min(ok, world);
    if (!ok)
    {
        throw std::runtime_error("Invalid OTF reference forces");
    }
    if (stress)
    {
        try
        {
            solver.cal_stress(c, s);
        }
        catch (const std::exception &)
        {
            ok = 0;
        }
    }
    std::vector<double> result(1, e);
    if (f.nr == c.nat && f.nc == 3 && (!stress || (s.nr == 3 && s.nc == 3)))
    {
        result.insert(result.end(), f.c, f.c + 3 * c.nat);
        if (stress)
        {
            result.insert(result.end(), s.c, s.c + 9);
        }
    }
    else
    {
        ok = 0;
    }
    ok = ok && finite_values(result);
    Parallel::reduce_min(ok, world);
    if (!ok)
    {
        throw std::runtime_error("Invalid OTF reference energy, forces or stress");
    }
    return result;
}

std::array<double, 3> external_pressure(const Parameter &p)
{
    return {{p.inp.press1 / pressure_unit, p.inp.press2 / pressure_unit, p.inp.press3 / pressure_unit}};
}

std::vector<double> training_units(const std::vector<double> &native, int n, const Parameter &p)
{
    std::vector<double> y(1 + 3 * n + (p.inp.cal_stress ? 6 : 0));
    y[0] = native.at(0) * ry;
    for (int i = 1; i <= 3 * n; ++i)
    {
        y[i] = native.at(i) * ry / bohr;
    }
    if (p.inp.cal_stress)
    {
        const std::array<double, 3> ext = external_pressure(p);
        const int first = 1 + 3 * n;
        for (int j = 0; j < 6; ++j)
        {
            const int a = stress_axes[j][0];
            const int b = stress_axes[j][1];
            const double s = 0.5 * (native.at(first + 3 * a + b) + native.at(first + 3 * b + a));
            y[first + j] = (s + (a == b ? ext[a] : 0)) * ry / std::pow(bohr, 3);
        }
    }
    return y;
}

std::vector<double> solver_units(const std::vector<double> &y, int n, const Parameter &p)
{
    std::vector<double> native(1 + 3 * n + (p.inp.cal_stress ? 9 : 0));
    native[0] = y.at(0) / ry;
    for (int i = 1; i <= 3 * n; ++i)
    {
        native[i] = y.at(i) * bohr / ry;
    }
    if (p.inp.cal_stress)
    {
        const std::array<double, 3> ext = external_pressure(p);
        const int first = 1 + 3 * n;
        for (int j = 0; j < 6; ++j)
        {
            const int a = stress_axes[j][0];
            const int b = stress_axes[j][1];
            const double s = y.at(first + j) * std::pow(bohr, 3) / ry - (a == b ? ext[a] : 0);
            native[first + 3 * a + b] = native[first + 3 * b + a] = s;
        }
    }
    return native;
}

void publish(
    MDCell &md,
    const std::vector<double> &native,
    bool cal_stress,
    double &energy,
    ModuleBase::matrix &stress)
{
    const int n = md.backing_unitcell().nat;
    if (native.size() != static_cast<std::size_t>(1 + 3 * n + (cal_stress ? 9 : 0)))
    {
        throw std::runtime_error("Invalid OTF force frame");
    }
    energy = 0.5 * native[0];
    ModuleBase::matrix forces(n, 3);
    for (int i = 0; i < 3 * n; ++i)
    {
        forces.c[i] = 0.5 * native[1 + i];
    }
    md.set_forces(forces);
    if (cal_stress)
    {
        for (int i = 0; i < 9; ++i)
        {
            stress.c[i] = 0.5 * native[1 + 3 * n + i];
        }
    }
}
} // namespace Otf
} // namespace ModuleMD
