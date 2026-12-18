#ifndef ABACUS_OTF_DENSITY_H
#define ABACUS_OTF_DENSITY_H

#include "source_md/module_snap/snap_descriptor.h"

#include <array>
#include <vector>

namespace ModuleMD
{
namespace Otf
{
/// Standard, species-resolved radial density and self-interaction-corrected angular power spectrum.
class DensityDescriptor
{
  public:
    static constexpr double radial_cutoff = 8.0;
    static constexpr double angular_cutoff = 5.0;
    static int width(int species);
    using Gradient = std::array<std::vector<double>, 3>;
    static std::vector<double> evaluate(
        int species, const std::vector<SNAP::Neighbor> &neighbors, std::vector<Gradient> &gradients);
};
} // namespace Otf
} // namespace ModuleMD
#endif
