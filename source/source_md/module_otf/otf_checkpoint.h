#ifndef ABACUS_OTF_CHECKPOINT_H
#define ABACUS_OTF_CHECKPOINT_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <string>
#include <unordered_map>
#include <vector>

namespace ModuleMD
{
namespace Otf
{
/// @brief A reference label and the geometry at which it was evaluated.
struct Label
{
    int step = -1;
    std::vector<double> geometry; ///< Lattice in angstrom, then fractional coordinates.
    std::vector<double> values;   ///< Total energy (eV), forces (eV/angstrom) and optional stresses (eV/angstrom^3).
};

/// @brief Index DFT-labelled geometries and retain their order for checkpoint replay.
class TrainingStore
{
  public:
    bool contains(const std::vector<double> &geometry) const;
    void add(Label sample);
    void save(std::ostream &out) const;
    void restore(
        std::istream &in,
        int max_step,
        int atoms,
        int rows);
    void restore(
        std::istream &in,
        int max_step,
        int atoms,
        int rows,
        int seed_count);
    const std::vector<Label> &records() const { return records_; }
    void set_species(const std::vector<int> &counts) { counts_ = counts; }
    int size() const { return static_cast<int>(records_.size()); }

  private:
    std::vector<Label> records_;
    std::vector<int> counts_;
    std::unordered_multimap<std::uint64_t, std::size_t> index_;
};

std::string publish_bundle(
    const std::string &output, const std::vector<std::string> &files,
    const std::function<void(const std::string &)> &write);
void verify_bundle_file(const std::string &path);
std::string new_trajectory(const std::string &output);
void archive_label(
    const std::string &output,
    const std::string &trajectory,
    std::uint64_t settings,
    const Label &sample);
void report_uncommitted(
    const std::string &generation,
    const std::string &run,
    std::uint64_t settings,
    int step,
    std::ostream &log);
std::string new_generation(const std::string &output);
/// @brief Publish CURRENT after the integrator, structure and OTF state agree on the step.
void publish_generation(const std::string &output, const std::string &dir, int step);
} // namespace Otf
} // namespace ModuleMD
#endif // ABACUS_OTF_CHECKPOINT_H
