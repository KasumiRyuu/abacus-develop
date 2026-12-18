#ifndef ABACUS_OTF_FEATURES_H
#define ABACUS_OTF_FEATURES_H

#include "otf_model.h"
#include "source_md/module_snap/snap_descriptor.h"
#include "source_md/module_snap/snap_model.h"

#include <memory>
#include <string>
#include <vector>

struct MD_para;
class UnitCell;
namespace ModuleMD
{
namespace Otf
{
/// Symmetric stress components ordered as xx, yy, zz, yz, xz, xy.
extern const int stress_axes[6][2];

/// @brief Assemble energy features and their Cartesian and strain derivatives from local environments.
class Features
{
  public:
    Features(const std::vector<std::string> &elements, const MD_para &md);
    static int angular_order(const MD_para &md, int species);
    Design evaluate(const std::vector<double> &geometry, const std::vector<int> &counts, bool stress) const;
    const SNAP::ModelParameters &model_parameters() const { return parameters_; }
    int columns() const { return columns_; }
    Design evaluate(UnitCell &cell, bool stress) const;
    void add_center(
        Design &design,
        double volume,
        int center,
        int type,
        const std::vector<int> &atoms,
        const std::vector<SNAP::Neighbor> &neighbors) const;

  private:
    SNAP::ModelParameters parameters_;
    std::unique_ptr<SNAP::DescriptorEvaluator> snap_;
    bool collect_environments_;
    int columns_;
    std::vector<std::vector<double>> self_;
};
} // namespace Otf
} // namespace ModuleMD
#endif // ABACUS_OTF_FEATURES_H
