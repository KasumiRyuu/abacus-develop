#include "otf_model.h"

#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/lapack_connector.h"
#include "source_io/module_parameter/md_parameter.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

// LAPACK's minimum-norm SVD driver takes a column-major rectangular system.
extern "C" void dgelss_(
    const int *,
    const int *,
    const int *,
    double *,
    const int *,
    double *,
    const int *,
    double *,
    const double *,
    int *,
    double *,
    const int *,
    int *);

namespace ModuleMD
{
namespace Otf
{
namespace
{
const double one = 1.0;
const double zero = 0.0;
const int stride = 1;
} // namespace

Posterior::Precisions Posterior::evidence() const
{
    if (prior_setting_ > 0)
    {
        return {prior_setting_, 1, 0};
    }
    if (observations_ <= 0)
    {
        throw std::runtime_error("OTF evidence requires replay of the archived labels");
    }
    Precisions current = seed_;
    if (version_ && fitted_prior_ >= 1.e-14 && fitted_noise_ >= fitted_prior_)
    {
        current = {fitted_prior_, fitted_noise_, fitted_regularization_};
    }
    if (version_)
    {
        current.regularization = fitted_regularization_;
    }
    if (target_norm_sq_ == 0)
    {
        throw UnusableFit("OTF evidence has no nonzero training targets");
    }
    std::vector<double> vectors(precision_);
    std::vector<double> eigen(columns_);
    double query = 0;
    int lwork = -1;
    int info = 0;
    dsyev_("V", "L", &columns_, vectors.data(), &columns_, eigen.data(), &query, &lwork, &info);
    if (info || !(query >= 1 && query <= std::numeric_limits<int>::max()))
    {
        throw std::runtime_error("Invalid OTF evidence eigensolver workspace");
    }
    lwork = static_cast<int>(query);
    std::vector<double> work(lwork);
    dsyev_("V", "L", &columns_, vectors.data(), &columns_, eigen.data(), work.data(), &lwork, &info);
    if (info || !finite_values(eigen))
    {
        throw std::runtime_error("OTF evidence eigensystem failed");
    }
    const double largest = eigen.back();
    if (!(largest > 0))
    {
        throw UnusableFit("OTF evidence has no observed coefficient directions");
    }
    std::vector<double> projected(columns_);
    dgemv_(
        "T", &columns_, &columns_, &one, vectors.data(), &columns_, rhs_.data(), &stride, &zero, projected.data(),
        &stride);

    // The regularization floor persists across fits. The evidence loop compares
    // consecutive ridge ratios and half squared residuals in the scaled units.
    double epsilon = std::max(1.e-15, current.regularization / 2);
    double old_ratio = 0;
    long double old_loss = 0;
    long double allowed_loss = 0;
    int reset = 10;
    for (int iteration = 1; iteration <= 50; ++iteration)
    {
        const double ridge = current.coefficient / current.observation;
        const double cutoff = epsilon * largest;
        long double gamma = 0;
        long double norm_sq = 0;
        long double residual = target_norm_sq_;
        for (int j = 0; j < columns_; ++j)
        {
            const double lambda = std::max(0.0, eigen[j]);
            if (lambda > 0)
            {
                const double denom = lambda + ridge;
                const long double weight = projected[j] / denom;
                gamma += lambda > cutoff ? lambda / denom : lambda / ridge;
                norm_sq += weight * weight;
                residual -= weight * (2.0L * projected[j] - lambda * weight);
            }
        }
        if (gamma <= 0 || gamma >= observations_ || norm_sq <= 0)
        {
            throw UnusableFit("OTF evidence has no identifiable finite precision");
        }
        // Exact fits cannot resolve a noise level beneath the precision of y^T y.
        residual =
            std::max(residual, static_cast<long double>(std::numeric_limits<double>::epsilon()) * target_norm_sq_);
        const long double loss = 0.5L * residual;
        const double beta = (observations_ - gamma) / residual;
        const double alpha = std::max(cutoff * beta, static_cast<double>(gamma / norm_sq));
        if (!(alpha > 0 && beta > 0) || !std::isfinite(alpha) || !std::isfinite(beta) || beta / alpha < 1.e-9)
        {
            throw UnusableFit("OTF Bayesian evidence requires excessive regularization");
        }
        const double ratio = alpha / beta;
        allowed_loss = iteration == 1 ? (current.regularization > 0 ? 1.2L * loss : 1.e8L)
                                      : std::max(allowed_loss, 1.2L * old_loss);
        bool converged = iteration > 1 && std::abs(ratio - old_ratio) < 0.03 * std::max(ratio, old_ratio) &&
                         std::abs(loss - old_loss) < 0.03L * std::max(loss, old_loss);
        --reset;
        if (iteration > 1 && loss > allowed_loss)
        {
            epsilon *= 2;
            reset = 10;
            converged = false;
        }
        else if (reset == 0)
        {
            epsilon *= 4;
            reset = 10;
        }
        if (iteration == 50)
        {
            throw UnusableFit("OTF Bayesian evidence did not converge in 50 iterations");
        }
        current = {alpha, beta, epsilon};
        if (converged)
        {
            return current;
        }
        old_ratio = ratio;
        old_loss = loss;
    }
    throw UnusableFit("OTF Bayesian evidence iteration exhausted");
}

void Posterior::commit_svd(const LeastSquares &batch, const Design &validation, int next_version)
{
    if (!pending_ || validation.columns != columns_ || next_version <= version_ || batch.targets.empty() ||
        batch.targets.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() - columns_) ||
        batch.rows.size() != batch.targets.size() * columns_)
    {
        throw std::invalid_argument("Invalid OTF batch for SVD refit");
    }
    const int data_rows = static_cast<int>(batch.targets.size());
    const int m = data_rows + columns_;
    if (static_cast<std::size_t>(m) > std::vector<double>().max_size() / columns_)
    {
        throw std::length_error("OTF augmented design exceeds matrix index range");
    }
    std::vector<double> a(static_cast<std::size_t>(m) * columns_, 0.0);
    std::vector<double> b(batch.targets);
    b.resize(m, 0.0);
    const Precisions precision = evidence();
    // Stacking the prior under the design gives the same mean as the Bayesian solve.
    for (int j = 0; j < columns_; ++j)
    {
        double *column = a.data() + static_cast<std::size_t>(j) * m;
        for (int i = 0; i < data_rows; ++i)
        {
            column[i] = batch.rows[static_cast<std::size_t>(i) * columns_ + j];
        }
        column[data_rows + j] = std::sqrt(precision.coefficient / precision.observation);
    }
    const double rcond = -1.0;
    std::vector<double> singular(columns_);
    int rank = 0;
    int info = 0;
    int lwork = -1;
    double query = 0;
    dgelss_(&m, &columns_, &stride, a.data(), &m, b.data(), &m, singular.data(), &rcond, &rank, &query, &lwork, &info);
    if (info || !std::isfinite(query) || query < 1 || query > std::numeric_limits<int>::max())
    {
        throw std::runtime_error("OTF SVD workspace query failed");
    }
    lwork = static_cast<int>(query);
    std::vector<double> work(lwork);
    dgelss_(
        &m, &columns_, &stride, a.data(), &m, b.data(), &m, singular.data(), &rcond, &rank, work.data(), &lwork, &info);
    b.resize(columns_);
    if (info || rank < 1 || !finite_values(b))
    {
        throw std::runtime_error("OTF SVD refit failed");
    }
    for (int i = 0; i < validation.rows; ++i)
    {
        const double offset = i == 0 ? validation.atoms * energy_offset_ : 0;
        if (!std::isfinite(std::inner_product(b.begin(), b.end(), validation.row(i), offset)))
        {
            throw std::runtime_error("Invalid OTF SVD reference-frame prediction");
        }
    }
    weights_.swap(b);
    factor_.clear();
    fitted_prior_ = precision.coefficient;
    fitted_noise_ = precision.observation;
    fitted_regularization_ = precision.regularization;
    version_ = next_version;
    pending_ = 0;
}

} // namespace Otf
} // namespace ModuleMD
