#ifndef ABACUS_OTF_FIT_H
#define ABACUS_OTF_FIT_H

#include "otf_basis.h"
#include "otf_checkpoint.h"
#include "otf_model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct MD_para;
namespace ModuleMD
{
namespace Otf
{
class Features;
struct Database
{
    std::vector<std::string> elements;
    std::vector<int> counts;
    bool stress = false;
    std::uint64_t signature = 0;
    TrainingStore labels;
    ReferenceSpace references;
    std::string descriptor = "snap"; ///< Untagged historical dictionaries contain SNAP coordinates.
    int twojmax = 0;
    double cutoff = 0;
    int limit = 0;
    double tolerance = 0;
    int window = 0;
    bool reuse_references(const MD_para &settings) const;
    bool same_descriptor(const MD_para &settings) const;
};
Database load_database(const std::string &path);

/// A published basis and posterior always belong to the same fit.
class Fit
{
  public:
    Fit(const MD_para &settings, int columns);
    void initialize_limit(const std::vector<int> &counts);
    void seed_dictionary(const Database &source);
    Prediction predict(const Design &raw) const;
    void observe(
        const Design &raw,
        const std::vector<double> &label,
        const Prediction &prediction,
        double threshold);
    void commit(const Features &features, const Database &db, const Design &validation);
    void refit(const Features &features, const Database &db);
    double spilling(const Design &raw) const;
    int references() const { return basis_.size(); }
    int limit() const { return limit_; }
    bool available() const { return model_->version() > 0 && status_ == Status::ready; }
    const char *deferred_reason() const { return status_ == Status::evidence ? "evidence" : "local-references"; }
    const Posterior &model() const { return *model_; }
    void save_database(const std::string &path, const Database &db) const;
    void save(std::ostream &out) const;
    void restore(std::istream &in, int species, bool legacy);
    void restore_mean(std::istream &in, int species);
    std::string publish(
        const std::string &output,
        const Features &features,
        const Database &db,
        bool bayesian) const;

  private:
    const MD_para &settings_;
    int columns_;
    int limit_;
    enum class Status
    {
        ready,
        insufficient_references,
        evidence
    };
    Status status_ = Status::ready;
    ReferenceSpace basis_;
    std::vector<Environment> pending_references_;
    std::vector<double> frozen_weights_;
    double frozen_offset_ = 0;
    std::unique_ptr<Posterior> model_;
};

void offline_fit(const MD_para &settings, const std::string &output, std::ostream &log);
} // namespace Otf
} // namespace ModuleMD
#endif
