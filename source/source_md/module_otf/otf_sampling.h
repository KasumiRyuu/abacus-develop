#ifndef ABACUS_OTF_SAMPLING_H
#define ABACUS_OTF_SAMPLING_H

#include "otf_model.h"

#include <iosfwd>
#include <vector>

struct MD_para;
namespace ModuleMD
{
namespace Otf
{
/// Sampling history changes only after a physical frame has been accepted.
class Sampling
{
  public:
    explicit Sampling(double threshold) : force_threshold(threshold) {}
    Decision decide_step(
        const MD_para &settings,
        const Prediction &prediction,
        double spilling,
        bool trained,
        bool final_node,
        int step) const;
    void accept(
        const MD_para &settings,
        const Decision &decision,
        const Prediction &prediction,
        int step,
        bool reference,
        bool fitted,
        double postfit_force);
    void save(std::ostream &out) const;
    void restore(std::istream &in, const MD_para &settings, int step);
    double force_threshold;
    double max_force = 0;
    double max_stress = 0;
    int last_sample = -1;
    int regular = 0;
    int strong = 0;
    int deferred = 0;
    int failures = 0;
    int checks = 0;
    int interval(const MD_para &settings) const;
    int fits = 0;

  private:
    void update_threshold(const MD_para &settings, double sample);
    std::vector<double> history_;
};
} // namespace Otf
} // namespace ModuleMD
#endif
