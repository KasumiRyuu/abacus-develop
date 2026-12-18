#include "otf_sampling.h"

#include "source_io/module_parameter/md_parameter.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <istream>
#include <limits>
#include <numeric>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>

namespace ModuleMD
{
namespace Otf
{
int Sampling::interval(const MD_para &md) const
{
    if (!md.md_otf_random_interval || last_sample < 0)
    {
        return md.md_otf_interval;
    }
    // Index the random stream by the last accepted training node, which is checkpointed.
    std::seed_seq seed{static_cast<unsigned>(md.md_seed), static_cast<unsigned>(last_sample)};
    std::minstd_rand rng(seed);
    const double sample = std::generate_canonical<double, 32>(rng);
    return std::max(1, static_cast<int>(std::round(sample * md.md_otf_interval)));
}

Decision Sampling::decide_step(
    const MD_para &md,
    const Prediction &p,
    double spill,
    bool trained,
    bool final_node,
    int step) const
{
    if (!trained)
    {
        return {Action::label, "warmup", -1};
    }
    if (!p.valid)
    {
        return {Action::refit, "invalid-prediction", -1};
    }
    const double estimate = md.md_otf_criterion == "spilling" ? spill : p.force_sigma;
    double ratio = 0;
    if (estimate > 0)
    {
        ratio = force_threshold > 0 ? estimate / force_threshold : std::numeric_limits<double>::infinity();
    }
    if (estimate > md.md_otf_high_factor * force_threshold)
    {
        return {Action::refit, "high", ratio};
    }
    // ABACUS step zero corresponds to the first ionic step.
    const bool check = md.md_otf_test_interval > 0 && step % md.md_otf_test_interval == 0;
    if (estimate <= force_threshold)
    {
        if (check)
        {
            return {Action::check, "validation", ratio};
        }
        return {Action::predict, "accepted", ratio};
    }
    if (last_sample >= 0 && step - last_sample < interval(md))
    {
        if (check)
        {
            return {Action::check, "validation-interval", ratio};
        }
        return {Action::predict, "interval", ratio};
    }
    return {final_node ? Action::refit : Action::label, "threshold", ratio};
}

void Sampling::accept(
    const MD_para &md,
    const Decision &decision,
    const Prediction &prediction,
    int step,
    bool reference,
    bool fitted,
    double postfit_force)
{
    const std::string reason(decision.reason);
    regular += reason == "threshold";
    strong += reason == "high";
    deferred += reason == "interval" || reason == "validation-interval";
    checks += decision.action == Action::check;
    fits += fitted;
    if (reference)
    {
        last_sample = step;
    }
    if (prediction.valid)
    {
        max_force = std::max(max_force, prediction.force_sigma);
        max_stress = std::max(max_stress, prediction.stress_sigma);
    }
    if (!md.md_otf_adaptive || (md.md_otf_adaptive == 1 && !fitted) ||
        (md.md_otf_adaptive == 2 && fits < md.md_otf_history))
    {
        return;
    }
    // A fit evaluates both the incoming and the updated model at the same geometry.
    if (md.md_otf_adaptive == 2 && fitted && fits > md.md_otf_history && prediction.valid)
    {
        update_threshold(md, prediction.force_sigma);
    }
    if (fitted || prediction.valid)
    {
        update_threshold(md, fitted ? postfit_force : prediction.force_sigma);
    }
}

void Sampling::update_threshold(const MD_para &md, double sample)
{
    if (sample < 0 || !std::isfinite(sample))
    {
        return;
    }
    history_.push_back(sample);
    const int window = md.md_otf_adaptive == 2 ? 400 : md.md_otf_history;
    if (static_cast<int>(history_.size()) > window)
    {
        history_.erase(history_.begin());
    }
    if (static_cast<int>(history_.size()) < (md.md_otf_adaptive == 2 ? window / 2 : window))
    {
        return;
    }
    const double n = history_.size();
    const double mean = std::accumulate(history_.begin(), history_.end(), 0.0) / n;
    double variance = 0;
    double covariance = 0;
    for (std::size_t i = 0; i < history_.size(); ++i)
    {
        const double delta = history_[i] - mean;
        variance += delta * delta;
        covariance += (i - (n - 1) / 2) * delta;
    }
    const double slope = 12 * covariance / (n * (n * n - 1));
    if (md.md_otf_adaptive == 1 &&
        (std::abs(slope) >= md.md_otf_slope * mean || std::sqrt(variance / n) >= md.md_otf_spread * mean))
    {
        return;
    }
    const double next =
        (mean + (md.md_otf_adaptive == 2 ? slope * ((n - 1) / 2 - n / (history_.size() == 400 ? 4 : 2)) : 0)) *
        (1 + md.md_otf_margin);
    if (std::isfinite(next) && next > 0)
    {
        force_threshold = next;
    }
}

void Sampling::save(std::ostream &out) const
{
    out << std::setprecision(17) << force_threshold << ' ' << max_force << ' ' << max_stress << ' ' << last_sample
        << ' ' << regular << ' ' << strong << ' ' << deferred << ' ' << failures << ' ' << fits << ' '
        << history_.size() << ' ' << checks << '\n';
    write_values(out, history_);
}
void Sampling::restore(std::istream &in, const MD_para &md, int step)
{
    int count;
    if (!(in >> force_threshold >> max_force >> max_stress >> last_sample >> regular >> strong >> deferred >>
            failures >> fits >> count >> checks) ||
        force_threshold < 0 || !std::isfinite(force_threshold) || !std::isfinite(max_force) ||
        !std::isfinite(max_stress) || max_force < 0 || max_stress < 0 || last_sample < -1 || last_sample > step ||
        regular < 0 || strong < 0 || deferred < 0 || failures < 0 || fits < 0 || count < 0 ||
        count > (md.md_otf_adaptive == 2 ? 400 : md.md_otf_history) || (!md.md_otf_adaptive && count != 0) ||
        checks < 0 || checks > static_cast<long long>(step) + 1)
    {
        throw std::runtime_error("Invalid OTF sampling history");
    }
    history_.resize(count);
    read_values(in, history_);
    for (double x : history_)
    {
        if (x < 0)
        {
            throw std::runtime_error("Invalid OTF force-error history");
        }
    }
}
} // namespace Otf
} // namespace ModuleMD
