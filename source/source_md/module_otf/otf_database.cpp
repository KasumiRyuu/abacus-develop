#include "otf_fit.h"

#include "otf_features.h"
#include "source_io/module_parameter/md_parameter.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

namespace ModuleMD
{
namespace Otf
{
namespace
{
void close_file(std::ofstream &out)
{
    out.close();
    if (!out)
    {
        throw std::runtime_error("OTF model file write failed");
    }
}

} // namespace

bool Database::same_descriptor(const MD_para &s) const
{
    return descriptor == s.md_otf_descriptor &&
           (descriptor == "density" ||
               (twojmax == Features::angular_order(s, elements.size()) && cutoff == s.md_otf_rcut));
}
bool Database::reuse_references(const MD_para &s) const
{
    return (s.md_otf_mode == "refit" || s.md_otf_mode == "refitbayesian") && s.md_otf_basis_limit != 0 &&
           !references.legacy() && references.size() && same_descriptor(s) &&
           (s.md_otf_basis_limit < 0 || limit == s.md_otf_basis_limit) && window == s.md_otf_max_frames;
}

void Fit::save_database(const std::string &path, const Database &db) const
{
    std::ofstream out(path);
    const bool density = settings_.md_otf_descriptor == "density";
    out << "ABACUS_OTF_DATA " << (density ? 4 : 3) << ' ' << db.signature << ' ' << db.elements.size() << ' '
        << db.stress << '\n';
    for (std::size_t i = 0; i < db.elements.size(); ++i)
    {
        out << db.elements[i] << ' ' << db.counts.at(i) << '\n';
    }
    // A portable database uses its own ordered record indices, independent of the ionic trajectory.
    out << db.labels.size() << '\n';
    int index = 0;
    for (const Label &s : db.labels.records())
    {
        out << index++ << '\n';
        write_values(out, s.geometry);
        write_values(out, s.values);
    }
    out << std::setprecision(17);
    if (density)
    {
        out << "DENSITY_BASIS_V1 ";
    }
    else
    {
        out << "SNAP_BASIS " << Features::angular_order(settings_, db.elements.size()) << ' ' << settings_.md_otf_rcut
            << ' ';
    }
    out << limit_ << ' ' << settings_.md_otf_select_tol << ' ' << settings_.md_otf_max_frames << '\n';
    basis_.save(out);
    close_file(out);
}
Database load_database(const std::string &path)
{
    verify_bundle_file(path);
    std::ifstream in(path);
    Database db;
    std::string tag;
    int version;
    int species;
    if (!(in >> tag >> version >> db.signature >> species >> db.stress) || tag != "ABACUS_OTF_DATA" ||
        (version < 1 || version > 4) || species < 1 || species > 6)
    {
        throw std::runtime_error("Invalid OTF database header");
    }
    long long atoms = 0;
    std::set<std::string> seen;
    for (int i = 0; i < species; ++i)
    {
        std::string name;
        int count;
        if (!(in >> name >> count) || count < 1 || !seen.insert(name).second)
        {
            throw std::runtime_error("Invalid OTF database species");
        }
        db.elements.push_back(name);
        db.counts.push_back(count);
        atoms += count;
    }
    if (atoms > (INT_MAX - 7) / 3)
    {
        throw std::runtime_error("OTF database atom count too large");
    }
    db.labels.set_species(db.counts);
    db.labels.restore(in, INT_MAX - 1, atoms, 1 + 3 * atoms + (db.stress ? 6 : 0));
    if (version >= 2)
    {
        in >> tag;
        if (version == 4 && tag == "DENSITY_BASIS_V1")
        {
            db.descriptor = "density";
        }
        else if (version == 4 || tag != "SNAP_BASIS" || !(in >> db.twojmax >> db.cutoff) || db.twojmax < 1 ||
                 db.twojmax > 6 || !std::isfinite(db.cutoff) || db.cutoff <= 0)
        {
            throw std::runtime_error("Invalid OTF database descriptor");
        }
        if (!(in >> db.limit >> db.tolerance >> db.window) || db.limit < (version == 4 ? 1 : 0) ||
            !(db.tolerance > 0 && db.tolerance < 1) || db.window < 0)
        {
            throw std::runtime_error("Invalid OTF database reference-space metadata");
        }
        MD_para shape;
        shape.md_otf_descriptor = db.descriptor;
        if (db.descriptor == "snap")
        {
            shape.md_otf_twojmax = db.twojmax;
            shape.md_otf_rcut = db.cutoff;
        }
        const Features features(db.elements, shape);
        db.references.restore(in, features.columns(), species, db.limit);
    }
    if (!db.labels.size() || in >> tag)
    {
        throw std::runtime_error("Empty or invalid OTF training database");
    }
    return db;
}

std::string Fit::publish(
    const std::string &output,
    const Features &f,
    const Database &db,
    bool bayesian) const
{
    if (!available())
    {
        throw std::runtime_error("Cannot export an unavailable OTF model");
    }
    const bool kernel = settings_.md_otf_basis_limit && !basis_.legacy();
    std::vector<std::string> files{"training.otf"};
    if (!kernel)
    {
        files.push_back("potential.snapcoeff");
        files.push_back("potential.snapparam");
    }
    if (bayesian || kernel)
    {
        files.push_back(bayesian ? "posterior.otf" : "potential.otf");
    }
    return publish_bundle(
        output, files,
        [&](const std::string &dir)
        {
            save_database(dir + "training.otf", db);
            const std::vector<std::string> &symbols = db.elements;
            if (!kernel)
            {
                const SNAP::ModelParameters &p = f.model_parameters();
                const std::vector<double> weights = basis_.legacy() && settings_.md_otf_basis_limit
                                                        ? basis_.expand(model_->weights(), columns_)
                                                        : model_->weights();
                const int width = (columns_ - 1) / symbols.size();
                std::ofstream coeff(dir + "potential.snapcoeff");
                coeff << std::setprecision(17) << symbols.size() << ' ' << width + 1 << '\n';
                for (std::size_t i = 0; i < symbols.size(); ++i)
                {
                    coeff << symbols[i] << ' ' << p.element_radii[i] << ' ' << p.element_weights[i] << '\n';
                    coeff << model_->offset() + weights.at(0) << '\n';
                    for (int j = 0; j < width; ++j)
                    {
                        coeff << weights.at(1 + i * width + j) << '\n';
                    }
                }
                close_file(coeff);
                std::ofstream params(dir + "potential.snapparam");
                params << std::setprecision(17) << "rcutfac 1\ntwojmax " << p.twojmax << "\nrfac0 " << p.rfac0
                       << "\nrmin0 0\nbzeroflag 1\nchemflag 1\n";
                close_file(params);
            }
            if (bayesian || kernel)
            {
                std::ofstream file(dir + (bayesian ? "posterior.otf" : "potential.otf"));
                file << (bayesian ? "ABACUS_OTF_POSTERIOR " : "ABACUS_OTF_MEAN ") << std::setprecision(17);
                if (settings_.md_otf_descriptor == "density")
                {
                    file << "2 density-v1 ";
                }
                else
                {
                    file << "1 " << settings_.md_otf_rcut << ' ' << f.model_parameters().twojmax << ' ';
                }
                file << limit_ << ' ' << symbols.size() << '\n';
                for (const std::string &name : symbols)
                {
                    file << name << '\n';
                }
                if (bayesian)
                {
                    save(file);
                }
                else
                {
                    basis_.save(file);
                    file << std::setprecision(17) << model_->offset() << '\n';
                    write_values(file, model_->weights());
                }
                close_file(file);
            }
        });
}

void offline_fit(const MD_para &md, const std::string &output, std::ostream &log)
{
    const Database db = load_database(md.md_otf_data);
    if (md.md_otf_require_stress && !db.stress)
    {
        throw std::runtime_error("The OTF database has no stress labels");
    }
    Features f(db.elements, md);
    Fit fit(md, f.columns());
    fit.refit(f, db);
    const bool bayesian = md.md_otf_mode != "refit";
    const std::string dir = fit.publish(output, f, db, bayesian);
    log << " OTF_OFFLINE mode=" << md.md_otf_mode << " samples=" << db.labels.size()
        << " active=" << fit.model().samples() << " references=" << fit.references()
        << " reference_space=" << (db.reuse_references(md) ? "reused" : (md.md_otf_basis_limit ? "selected" : "dense"))
        << " solver=" << (md.md_otf_mode == "refit" ? "svd" : "bayesian") << " calls=0 directory=" << dir << std::endl;
}
} // namespace Otf
} // namespace ModuleMD
