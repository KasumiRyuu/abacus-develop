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
int reference_limit(const MD_para &md, const std::vector<int> &counts)
{
    if (md.md_otf_basis_limit >= 0)
    {
        return md.md_otf_basis_limit;
    }
    const long long steps = std::max(static_cast<long long>(md.md_nstep), 2LL * md.md_otf_batch);
    return static_cast<int>(std::min(1500LL, steps * *std::max_element(counts.begin(), counts.end())));
}
} // namespace
Fit::Fit(const MD_para &md, int columns) : settings_(md), columns_(columns), limit_(md.md_otf_basis_limit)
{
    const int dimension = md.md_otf_basis_limit ? 1 : columns;
    model_.reset(new Posterior(dimension, md));
}

void Fit::initialize_limit(const std::vector<int> &counts)
{
    if (counts.empty() || *std::min_element(counts.begin(), counts.end()) <= 0)
    {
        throw std::invalid_argument("Invalid OTF species counts");
    }
    if (limit_ < 0)
    {
        limit_ = reference_limit(settings_, counts);
    }
}

void Fit::seed_dictionary(const Database &source)
{
    initialize_limit(source.counts);
    if (!limit_ || source.references.legacy() || !source.references.size() || !source.same_descriptor(settings_))
    {
        return;
    }
    if (settings_.md_otf_basis_limit < 0)
    {
        std::map<int, int> counts;
        int largest = 0;
        for (const Environment &q : source.references.references())
        {
            largest = std::max(largest, ++counts[q.first]);
        }
        if (largest > INT_MAX - limit_)
        {
            throw std::runtime_error("Seeded OTF dictionary exceeds the maximum index");
        }
        limit_ += largest;
    }
    basis_.select(source.references.references(), limit_, settings_.md_otf_select_tol);
}
Prediction Fit::predict(const Design &raw) const
{
    if (frozen_weights_.empty())
    {
        return settings_.md_otf_basis_limit ? model_->predict(basis_.project(raw)) : model_->predict(raw);
    }
    const Design d = basis_.project(raw);
    Prediction p;
    p.values.resize(d.rows);
    for (int i = 0; i < d.rows; ++i)
    {
        const double offset = i == 0 ? raw.atoms * frozen_offset_ : 0;
        p.values[i] = std::inner_product(frozen_weights_.begin(), frozen_weights_.end(), d.row(i), offset);
    }
    p.valid = finite_values(p.values);
    return p;
}

void Fit::observe(
    const Design &raw,
    const std::vector<double> &label,
    const Prediction &prediction,
    double threshold)
{
    if (label.size() != static_cast<std::size_t>(raw.rows) || !finite_values(label))
    {
        throw std::invalid_argument("Invalid OTF reference label");
    }
    if (settings_.md_otf_basis_limit)
    {
        const std::vector<double> scores = settings_.md_otf_criterion == "spilling"
                                               ? basis_.atom_spilling(raw.environments)
                                               : prediction.atom_force_sigma;
        if (raw.environments.size() != static_cast<std::size_t>(raw.atoms) ||
            (prediction.valid && scores.size() != raw.environments.size()))
        {
            throw std::runtime_error("Missing OTF atom-resolved selection scores");
        }
        for (int i = 0; i < raw.atoms; ++i)
        {
            if (!prediction.valid || scores[i] > settings_.md_otf_local_scale * threshold)
            {
                pending_references_.push_back(raw.environments[i]);
            }
        }
    }
    model_->stage_sample();
}

double Fit::spilling(const Design &raw) const { return basis_.spilling(raw.environments); }

void Fit::commit(const Features &f, const Database &db, const Design &)
{
    if (model_->pending())
    {
        refit(f, db);
    }
}

void Fit::refit(const Features &f, const Database &db)
{
    const int n = db.labels.size();
    if (!n)
    {
        throw std::runtime_error("Cannot fit an empty OTF database");
    }
    const int first = settings_.md_otf_max_frames ? std::max(0, n - settings_.md_otf_max_frames) : 0;
    initialize_limit(db.counts);
    ReferenceSpace candidate;
    if (db.reuse_references(settings_))
    {
        candidate = db.references;
        if (settings_.md_otf_basis_limit < 0)
        {
            limit_ = db.limit;
        }
    }
    else if (settings_.md_otf_basis_limit)
    {
        if (!model_->pending() && basis_.size() && !basis_.legacy())
        {
            candidate = basis_;
        }
        else if (model_->pending() && !basis_.legacy())
        {
            // A label keeps the atom selection made before this fit, using the then-active model and threshold.
            candidate = basis_;
            if (!pending_references_.empty())
            {
                std::vector<Environment> centers = basis_.references();
                centers.insert(centers.end(), pending_references_.begin(), pending_references_.end());
                candidate.select(centers, limit_, settings_.md_otf_select_tol);
            }
        }
        else
        {
            // A label-only seed or select pass has no prior atom-resolved Bayesian errors.
            std::vector<Environment> centers;
            const std::size_t block = std::max(512, limit_);
            for (int i = first; i < n; ++i)
            {
                Design raw = f.evaluate(db.labels.records()[i].geometry, db.counts, false);
                centers.insert(centers.end(), raw.environments.begin(), raw.environments.end());
                if (centers.size() >= candidate.references().size() + block || i + 1 == n)
                {
                    candidate.select(centers, limit_, settings_.md_otf_select_tol);
                    centers = candidate.references();
                }
            }
        }
    }
    if (settings_.md_otf_basis_limit && !candidate.sufficient(db.counts.size(), settings_.md_otf_basis_min))
    {
        if (settings_.md_otf_mode != "train")
        {
            throw std::runtime_error("Too few independent local references per species after OTF sparsification");
        }
        status_ = Status::insufficient_references;
        if (!model_->version())
        {
            pending_references_ = candidate.references();
            while (model_->samples() < n)
            {
                model_->stage_sample();
            }
        }
        return;
    }
    const int width = settings_.md_otf_basis_limit ? candidate.size() + 1 : columns_;
    const bool fast = settings_.md_otf_mode == "refit";
    LeastSquares batch;
    std::unique_ptr<Posterior> fitted(new Posterior(width, settings_, *model_));
    try
    {
        fitted->configure_weights(
            db.labels.records(), first, std::accumulate(db.counts.begin(), db.counts.end(), 0), db.stress);
        for (int i = first; i < n; ++i)
        {
            const Label &s = db.labels.records()[i];
            Design raw = f.evaluate(s.geometry, db.counts, db.stress);
            Design selected = settings_.md_otf_basis_limit ? candidate.project(raw) : std::move(raw);
            fitted->observe(selected, s.values, fast ? &batch : nullptr);
            if (i + 1 == n)
            {
                if (fast)
                {
                    fitted->commit_svd(batch, selected, model_->version() + 1);
                }
                else
                {
                    fitted->commit(selected, model_->version() + 1);
                }
            }
        }
    }
    catch (const UnusableFit &)
    {
        if (settings_.md_otf_mode != "train")
        {
            throw;
        }
        status_ = Status::evidence;
        if (!model_->pending())
        {
            // An imported database can fail before its first online observation.
            pending_references_ = candidate.references();
            while (model_->samples() < n)
            {
                model_->stage_sample();
            }
        }
        return;
    }
    status_ = Status::ready;
    basis_ = std::move(candidate);
    model_.swap(fitted);
    pending_references_.clear();
}
void Fit::save(std::ostream &out) const
{
    out << (settings_.md_otf_descriptor == "density" ? "FIT_DENSITY1 " : "FIT5 ") << limit_ << ' '
        << static_cast<int>(status_) << ' ' << pending_references_.size() << '\n';
    for (const Environment &q : pending_references_)
    {
        out << q.first << '\n';
        write_values(out, q.values);
    }
    basis_.save(out);
    model_->save(out);
}
void Fit::restore(std::istream &in, int species, bool legacy)
{
    if (!legacy)
    {
        std::string marker;
        if (!(in >> marker))
        {
            throw std::runtime_error("Invalid OTF pending selection flag");
        }
        pending_references_.clear();
        if ((marker == "FIT_DENSITY1") != (settings_.md_otf_descriptor == "density"))
        {
            throw std::runtime_error(
                "OTF checkpoint descriptor mismatch. Historical trajectory checkpoints require md_otf_descriptor "
                "snap.");
        }
        if (marker == "FIT4" || marker == "FIT5" || marker == "FIT_DENSITY1")
        {
            int count;
            int status = 0;
            if (!(in >> limit_) || (marker != "FIT4" && !(in >> status)) || status < 0 || status > 2 ||
                !(in >> count) || limit_ < 0 ||
                (settings_.md_otf_basis_limit >= 0 && limit_ != settings_.md_otf_basis_limit) || count < 0 ||
                species < 1 || (columns_ - 1) % species)
            {
                throw std::runtime_error("Invalid OTF pending local reference count");
            }
            status_ = static_cast<Status>(status);
            const int width = (columns_ - 1) / species;
            for (int i = 0; i < count; ++i)
            {
                Environment q;
                if (!(in >> q.first) || q.first < 1 || q.first > columns_ - width || (q.first - 1) % width)
                {
                    throw std::runtime_error("Invalid OTF pending local reference species");
                }
                q.values.resize(width);
                read_values(in, q.values);
                pending_references_.push_back(std::move(q));
            }
        }
        else if (marker != "0" && marker != "1")
        {
            throw std::runtime_error("Unknown OTF dictionary format");
        }
        basis_.restore(in, columns_, species, limit_);
    }
    const int dimension = settings_.md_otf_basis_limit ? basis_.size() + 1 : columns_;
    model_.reset(new Posterior(dimension, settings_));
    model_->restore(in);
}
void Fit::restore_mean(std::istream &in, int species)
{
    basis_.restore(in, columns_, species, settings_.md_otf_basis_limit);
    if (basis_.legacy() || !basis_.size() || !(in >> frozen_offset_) || !std::isfinite(frozen_offset_))
    {
        throw std::runtime_error("Invalid OTF frozen kernel mean");
    }
    frozen_weights_.resize(1 + basis_.size());
    read_values(in, frozen_weights_);
}
} // namespace Otf
} // namespace ModuleMD
