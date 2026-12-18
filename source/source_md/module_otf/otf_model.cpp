#include "otf_model.h"

#include "otf_checkpoint.h"
#include "otf_sampling.h"

#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/lapack_connector.h"
#include "source_io/module_parameter/md_parameter.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <istream>
#include <limits>
#include <numeric>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ModuleMD
{
namespace Otf
{
namespace
{
const double one = 1.0;
const double zero = 0.0;
const int stride = 1;

void check_columns(int n)
{
    if (n < 1 || n > std::numeric_limits<int>::max() / 3 ||
        static_cast<std::size_t>(n) > std::vector<double>().max_size() / n)
    {
        throw std::invalid_argument("OTF coefficient count exceeds matrix index range: " + std::to_string(n));
    }
}

// Energy per atom, three Cartesian force components, then six independent stresses.
int component(int row, int atoms)
{
    if (row == 0)
    {
        return 0;
    }
    return row <= 3 * atoms ? 1 + (row - 1) % 3 : 3 + (row - 3 * atoms);
}

const double kbar_to_ev_angstrom3 = 1.0 / 1602.176634;

double fixed_scale(const MD_para &md, int channel)
{
    return channel == 0 ? md.md_otf_energy_scale : (channel < 4 ? md.md_otf_force_scale : md.md_otf_stress_scale);
}

double relative_weight(const MD_para &md, int channel)
{
    return channel == 0 ? md.md_otf_energy_weight : (channel < 4 ? md.md_otf_force_weight : md.md_otf_stress_weight);
}

double fallback_scale(int channel) { return channel == 0 ? 0.005 : (channel < 4 ? 0.05 : 5 * kbar_to_ev_angstrom3); }

double max_abs(const std::vector<double> &v)
{
    double result = 0;
    for (const double x : v)
    {
        result = std::max(result, std::abs(x));
    }
    return result;
}

void triangular(
    const std::vector<double> &L,
    int n,
    double *block,
    int rows,
    char trans)
{
    dtrsm_("L", "L", &trans, "N", &n, &rows, &one, L.data(), &n, block, &n);
}
} // namespace

Design::Design(int n, int p, bool use_stress) : atoms(n), columns(p), rows(0), stress(use_stress)
{
    check_columns(p);
    if (n < 1 || n > (std::numeric_limits<int>::max() - 7) / 3)
    {
        throw std::invalid_argument("Invalid OTF atom count");
    }
    rows = 1 + 3 * n + (stress ? 6 : 0);
    if (static_cast<std::size_t>(rows) > values.max_size() / columns)
    {
        throw std::length_error("OTF design exceeds matrix index range");
    }
    values.resize(static_cast<std::size_t>(rows) * columns);
}

bool finite_values(const std::vector<double> &v)
{
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

void write_values(std::ostream &out, const std::vector<double> &v)
{
    out << v.size() << '\n' << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (double x : v)
    {
        out << x << ' ';
    }
    out << '\n';
}

void read_values(std::istream &in, std::vector<double> &v)
{
    std::size_t n;
    if (!(in >> n) || n != v.size())
    {
        throw std::runtime_error("Invalid OTF state array length");
    }
    for (double &x : v)
    {
        if (!(in >> x) || !std::isfinite(x))
        {
            throw std::runtime_error("Invalid OTF state array value");
        }
    }
}

Decision decide(
    const MD_para &md,
    const Prediction &p,
    bool trained,
    bool final_node)
{
    return Sampling(md.md_otf_force_tol).decide_step(md, p, 0.0, trained, final_node, 0);
}

Posterior::Posterior(int p, const MD_para &md) : Posterior(p, md, md.md_otf_prior) {}

Posterior::Posterior(int p, const MD_para &md, double prior) : settings_(md), prior_setting_(prior), columns_(p)
{
    check_columns(p);
    for (int k = 0; k < 10; ++k)
    {
        scales_[k] = fixed_scale(md, k) > 0 ? fixed_scale(md, k) : fallback_scale(k);
    }
    precision_.resize(static_cast<std::size_t>(p) * p, 0.0);
    rhs_.resize(p, 0.0);
    for (int i = 0; i < p; ++i)
    {
        precision_[static_cast<std::size_t>(i) * p + i] = prior_setting_;
    }
}

Posterior::Posterior(int p, const MD_para &md, const Posterior &previous) : Posterior(p, md, previous.prior_setting())
{
    if (previous.version() && previous.fitted_prior() >= 1.e-14 && previous.fitted_noise() >= previous.fitted_prior())
    {
        seed_ = {previous.fitted_prior(), previous.fitted_noise(), previous.fitted_regularization_};
    }
    seed_.regularization = previous.fitted_regularization_;
}

void Posterior::configure_weights(
    const std::vector<Label> &records,
    int first,
    int atoms,
    bool stress)
{
    if (samples_ || first < 0 || static_cast<std::size_t>(first) >= records.size() || atoms < 1 ||
        atoms > (std::numeric_limits<int>::max() - 7) / 3)
    {
        throw std::invalid_argument("Invalid OTF weighting window");
    }
    std::array<long double, 10> mean{}, m2{};
    std::array<long long, 10> count{};
    const int rows = 1 + 3 * atoms + (stress ? 6 : 0);
    for (std::size_t i = first; i < records.size(); ++i)
    {
        const std::vector<double> &y = records[i].values;
        if (y.size() != static_cast<std::size_t>(rows) || !finite_values(y))
        {
            throw std::invalid_argument("Invalid OTF labels for observation weighting");
        }
        for (int r = 0; r < rows; ++r)
        {
            const int k = component(r, atoms);
            const double value = r ? y[r] : y[0] / atoms;
            const long double delta = value - mean[k];
            mean[k] += delta / ++count[k];
            m2[k] += delta * (value - mean[k]);
        }
    }
    for (int k = 0; k < 10; ++k)
    {
        const double sd = count[k] ? std::sqrt(m2[k] / count[k]) : 0;
        // The source stress cutoff is in kbar. Stored OTF stresses use eV/angstrom^3.
        const double epsilon = k < 4 ? 1.e-10 : 1.e-10 * kbar_to_ev_angstrom3;
        if (fixed_scale(settings_, k) == 0 && sd > epsilon)
        {
            scales_[k] = sd / relative_weight(settings_, k);
            if (!std::isfinite(scales_[k]) || scales_[k] <= 0)
            {
                throw std::runtime_error("Invalid OTF statistical observation scale");
            }
        }
    }
    energy_offset_ = mean[0];
    centered_ = true;
}

void Posterior::observe(const Design &d, const std::vector<double> &label) { observe(d, label, nullptr); }

void Posterior::stage_sample()
{
    if (samples_ == std::numeric_limits<int>::max())
    {
        throw std::overflow_error("Too many OTF reference structures");
    }
    ++samples_;
    ++pending_;
}

void Posterior::observe(const Design &d, const std::vector<double> &label, LeastSquares *batch)
{
    if (d.columns != columns_ || label.size() != static_cast<std::size_t>(d.rows) || !finite_values(label) ||
        !finite_values(d.values))
    {
        throw std::invalid_argument("Invalid OTF reference or design matrix");
    }
    const double offset = samples_ || centered_ ? energy_offset_ : label[0] / d.atoms;
    std::vector<double> X(d.values);
    std::vector<double> y(label);
    y[0] -= d.atoms * offset;
    for (int i = 0; i < d.rows; ++i)
    {
        const double s = scales_[component(i, d.atoms)] * (i ? 1 : d.atoms);
        y[i] /= s;
        double *r = X.data() + static_cast<std::size_t>(i) * columns_;
        for (int j = 0; j < columns_; ++j)
        {
            r[j] /= s;
        }
    }
    if (!finite_values(X) || !finite_values(y))
    {
        throw std::runtime_error("OTF observation scaling overflow");
    }
    const double norm = std::inner_product(y.begin(), y.end(), y.begin(), target_norm_sq_);
    if (!std::isfinite(norm) || observations_ > std::numeric_limits<long long>::max() - d.rows)
    {
        throw std::runtime_error("OTF evidence statistics overflow");
    }
    if (batch)
    {
        const std::size_t max_rows = std::numeric_limits<int>::max() - columns_;
        if (batch->targets.size() + d.rows > max_rows)
        {
            throw std::runtime_error("OTF SVD row count exceeds the LAPACK integer range");
        }
    }
    if (!batch || prior_setting_ == 0)
    {
        // Bound each dot product before mutating the sufficient statistics. This
        // also protects cold or pending states that can reach disk before a fit.
        const long double x_bound = max_abs(X);
        const long double sum_bound = d.rows * x_bound;
        const long double safe_limit =
            std::numeric_limits<double>::max() * (1.0L - 4.0L * d.rows * std::numeric_limits<double>::epsilon());
        if (max_abs(precision_) + sum_bound * x_bound >= safe_limit ||
            max_abs(rhs_) + sum_bound * max_abs(y) >= safe_limit)
        {
            throw std::runtime_error("OTF normal equations would overflow; raw label retained");
        }
        dsyrk_("L", "N", &columns_, &d.rows, &one, X.data(), &columns_, &one, precision_.data(), &columns_);
        dgemv_("N", &columns_, &d.rows, &one, X.data(), &columns_, y.data(), &stride, &one, rhs_.data(), &stride);
    }
    if (batch)
    {
        batch->rows.insert(batch->rows.end(), X.begin(), X.end());
        batch->targets.insert(batch->targets.end(), y.begin(), y.end());
    }
    energy_offset_ = offset;
    target_norm_sq_ = norm;
    if (observations_ >= 0)
    {
        observations_ += d.rows;
    }
    stage_sample();
}

void Posterior::commit(const Design &validation) { commit(validation, version_ + 1); }

void Posterior::commit(const Design &validation, int next_version)
{
    if (next_version <= version_)
    {
        throw std::invalid_argument("Invalid OTF model generation");
    }
    if (pending_ == 0)
    {
        return;
    }
    std::vector<double> L(precision_);
    const Precisions precision = evidence();
    if (prior_setting_ == 0)
    {
        for (double &value : L)
        {
            value *= precision.observation;
        }
        for (int i = 0; i < columns_; ++i)
        {
            L[static_cast<std::size_t>(i) * columns_ + i] += precision.coefficient;
        }
    }
    std::vector<double> w(rhs_);
    for (double &value : w)
    {
        value *= precision.observation;
    }
    int info = 0;
    dpotrf_("L", &columns_, L.data(), &columns_, &info);
    if (info != 0 || !finite_values(L))
    {
        throw std::runtime_error("OTF posterior Cholesky failed");
    }
    triangular(L, columns_, w.data(), 1, 'N');
    triangular(L, columns_, w.data(), 1, 'T');
    if (!finite_values(w))
    {
        throw std::runtime_error("Non-finite OTF posterior mean");
    }
    if (validation.columns != columns_ || !predict_with(validation, L, w).valid)
    {
        throw std::runtime_error("OTF candidate failed its reference-frame prediction check");
    }
    fitted_prior_ = precision.coefficient;
    fitted_noise_ = precision.observation;
    fitted_regularization_ = precision.regularization;
    factor_.swap(L);
    weights_.swap(w);
    version_ = next_version;
    pending_ = 0;
}

double Posterior::mean_energy(const Design &d) const
{
    if (d.columns != columns_ || !version_)
    {
        throw std::logic_error("OTF energy has no matching model");
    }
    return d.atoms * energy_offset_ + std::inner_product(weights_.begin(), weights_.end(), d.values.begin(), 0.0);
}

Prediction Posterior::predict(const Design &d) const
{
    if (d.columns != columns_ || factor_.empty())
    {
        throw std::logic_error("OTF prediction has no matching model");
    }
    return predict_with(d, factor_, weights_);
}

Prediction Posterior::predict_with(
    const Design &d, const std::vector<double> &factor, const std::vector<double> &weights) const
{
    Prediction p;
    p.values.resize(d.rows);
    p.atom_force_sigma.resize(d.atoms);
    dgemv_(
        "T", &columns_, &d.rows, &one, d.values.data(), &columns_, weights.data(), &stride, &zero, p.values.data(),
        &stride);
    p.values[0] += d.atoms * energy_offset_;
    // For each force or stress row x, its posterior variance is the squared norm of L^{-1} x.
    std::vector<double> work(d.values.begin() + columns_, d.values.end());
    triangular(factor, columns_, work.data(), d.rows - 1, 'N');
    double atom_var = 0;
    for (int i = 1; i < d.rows; ++i)
    {
        const double *r = work.data() + static_cast<std::size_t>(i - 1) * columns_;
        double var = 0;
        for (int j = 0; j < columns_; ++j)
        {
            var += r[j] * r[j];
        }
        if (!std::isfinite(var))
        {
            return p;
        }
        if (i <= 3 * d.atoms)
        {
            atom_var += var;
            if (i % 3 == 0)
            {
                const double sigma = std::sqrt(atom_var);
                p.atom_force_sigma[i / 3 - 1] = sigma;
                p.force_sigma = std::max(p.force_sigma, sigma);
                atom_var = 0;
            }
        }
        else
        {
            p.stress_sigma = std::max(p.stress_sigma, std::sqrt(var));
        }
    }
    p.valid = finite_values(p.values) && std::isfinite(p.force_sigma) && std::isfinite(p.stress_sigma);
    return p;
}

} // namespace Otf
} // namespace ModuleMD
