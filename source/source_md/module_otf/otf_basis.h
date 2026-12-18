#ifndef ABACUS_OTF_BASIS_H
#define ABACUS_OTF_BASIS_H

#include "otf_model.h"

#include <iosfwd>
#include <map>
#include <vector>

namespace ModuleMD
{
namespace Otf
{
/// A species-specific dictionary of normalized local descriptors; each retained atom contributes one kernel column.
class ReferenceSpace
{
  public:
    int size() const { return static_cast<int>(references_.size()); }
    bool legacy() const { return legacy_; }
    const std::vector<Environment> &references() const { return references_; }
    double spilling(const std::vector<Environment> &centers) const;
    std::vector<double> atom_spilling(const std::vector<Environment> &centers) const;
    bool sufficient(int species, int minimum) const;
    void select(const std::vector<Environment> &centers, int per_species, double tolerance);
    Design project(const Design &raw) const;
    std::vector<double> expand(const std::vector<double> &weights, int raw_columns) const;
    void save(std::ostream &out) const;
    void restore(
        std::istream &in,
        int columns,
        int species,
        int limit);

  private:
    struct Metric
    {
        std::vector<int> indices;
        std::vector<double> vectors;
        std::vector<double> eigenvalues;
    };
    std::vector<Environment> references_;
    mutable std::map<int, Metric> metrics_;
    bool legacy_ = false;
};
} // namespace Otf
} // namespace ModuleMD
#endif
