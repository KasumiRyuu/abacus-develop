#ifndef ABACUS_OTF_MODEL_H
#define ABACUS_OTF_MODEL_H

#include <array>
#include <cstddef>
#include <iosfwd>
#include <map>
#include <stdexcept>
#include <vector>

struct MD_para;

namespace ModuleMD
{
namespace Otf
{
struct Label;

/// The archived labels do not yet support an evidence-optimized Bayesian model.
class UnusableFit : public std::runtime_error
{
  public:
    using std::runtime_error::runtime_error;
};

/// @brief Coordinates of one local atomic environment.
struct Environment
{
    int first; ///< First descriptor coordinate of this central species.
    std::vector<double> values;
};

/// @brief Total energy, 3N Cartesian forces, then optional xx, yy, zz, yz, xz, xy stress rows.
struct Design
{
    Design(int atoms, int columns, bool stress);
    int atoms;
    int columns;
    int rows;
    bool stress;
    std::vector<double> values;
    std::vector<Environment> environments;
    /// Sparse force and stress derivative rows of each atom's local descriptor.
    std::vector<std::map<int, std::vector<double>>> derivatives;
    const double *row(int i) const { return values.data() + static_cast<std::size_t>(i) * columns; }
    double *row(int i) { return values.data() + static_cast<std::size_t>(i) * columns; }
};

struct Prediction
{
    std::vector<double> values;
    std::vector<double> atom_force_sigma; ///< Per-atom square root of the trace of the force covariance.
    double force_sigma = 0;               ///< Maximum per-atom posterior force spread in eV/angstrom.
    double stress_sigma = 0;              ///< Maximum component spread in eV/angstrom^3.
    bool valid = false;
};

enum class Action
{
    predict,
    check,
    label,
    refit
};
struct Decision
{
    Action action;
    const char *reason;
    double ratio;
};
Decision decide(
    const MD_para &md,
    const Prediction &prediction,
    bool trained,
    bool final_node);

/// Weighted observation rows for a batch SVD refit.
struct LeastSquares
{
    std::vector<double> rows;
    std::vector<double> targets;
};

/// @brief Bayesian linear fit with separately accumulated and committed observations.
class Posterior
{
  public:
    Posterior(int columns, const MD_para &md);
    Posterior(int columns, const MD_para &md, double prior);
    Posterior(int columns, const MD_para &md, const Posterior &previous);
    double prior_setting() const { return prior_setting_; }
    double fitted_prior() const { return fitted_prior_; }
    double fitted_noise() const { return fitted_noise_; } ///< Precision of the scaled observations.
    void configure_weights(
        const std::vector<Label> &records,
        int first,
        int atoms,
        bool stress);
    Prediction predict(const Design &design) const;
    double mean_energy(const Design &design) const;
    void stage_sample(); ///< Mark an archived frame for the next complete refit.
    void observe(const Design &design, const std::vector<double> &label);
    void observe(const Design &design, const std::vector<double> &label, LeastSquares *batch);
    void commit_svd(const LeastSquares &batch, const Design &validation, int next_version);
    void commit(const Design &validation);
    void commit(const Design &validation, int next_version);
    double offset() const { return energy_offset_; }
    const std::vector<double> &weights() const { return weights_; }
    void save(std::ostream &out) const;
    void restore(std::istream &in);
    int version() const { return version_; }
    int samples() const { return samples_; }
    int pending() const { return pending_; }

  private:
    Prediction predict_with(
        const Design &design, const std::vector<double> &factor, const std::vector<double> &weights) const;
    struct Precisions
    {
        double coefficient;
        double observation;
        double regularization;
    };
    Precisions evidence() const;
    const MD_para &settings_;
    double prior_setting_;
    double fitted_prior_ = 0;
    double fitted_noise_ = 1;
    Precisions seed_{1, 1, 0};
    double fitted_regularization_ = 0;
    std::array<double, 10> scales_;
    bool centered_ = false;
    long long observations_ = 0;
    double target_norm_sq_ = 0;
    int columns_;
    int version_ = 0;
    int samples_ = 0;
    int pending_ = 0;
    double energy_offset_ = 0;
    // Weighted Gram matrix including pending rows. A fixed prior is already on its diagonal.
    std::vector<double> precision_;
    std::vector<double> rhs_;
    // Predictions use the factor and weights from the last successful commit.
    std::vector<double> factor_;
    std::vector<double> weights_;
};

bool finite_values(const std::vector<double> &values);
void write_values(std::ostream &out, const std::vector<double> &values);
void read_values(std::istream &in, std::vector<double> &values);
} // namespace Otf
} // namespace ModuleMD
#endif // ABACUS_OTF_MODEL_H
