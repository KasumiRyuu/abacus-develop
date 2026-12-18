#ifndef ABACUS_MD_RESTART_GENERATION_H
#define ABACUS_MD_RESTART_GENERATION_H

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

namespace ModuleIO
{
namespace MdRestart
{
constexpr std::uint64_t fnv_offset_basis = UINT64_C(14695981039346656037);

/// @brief Extend a 64-bit FNV-1a checksum with the next block of bytes.
inline std::uint64_t digest(const char *p, std::size_t n, std::uint64_t h)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        h ^= static_cast<unsigned char>(p[i]);
        h *= UINT64_C(1099511628211);
    }
    return h;
}

inline std::uint64_t file_digest(const std::string &name)
{
    std::ifstream in(name, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("Cannot open OTF input or checkpoint: " + name);
    }
    char buffer[16384];
    std::uint64_t h = fnv_offset_basis;
    while (in)
    {
        in.read(buffer, sizeof(buffer));
        h = digest(buffer, static_cast<std::size_t>(in.gcount()), h);
    }
    if (!in.eof())
    {
        throw std::runtime_error("Error reading " + name);
    }
    return h;
}

inline bool safe_name(const std::string &name, const std::string &prefix)
{
    return name.compare(0, prefix.size(), prefix) == 0 && name.size() > prefix.size() &&
           name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") ==
               std::string::npos;
}

inline void verify(const std::string &dir)
{
    std::ifstream manifest(dir + "otf.manifest");
    std::string magic;
    int version;
    if (!(manifest >> magic >> version) || magic != "ABACUS_OTF_GENERATION" || version < 1 || version > 3)
    {
        throw std::runtime_error("Missing or invalid otf.manifest in " + dir);
    }
    const char *files[] = {"STRU_restart", "Restart_md.txt", "OTF_STATE", "training.otf"};
    for (int i = 0; i < (version >= 2 ? 4 : 3); ++i)
    {
        const char *file = files[i];
        std::string name;
        std::uint64_t expected;
        if (!(manifest >> name >> expected) || name != file || file_digest(dir + name) != expected)
        {
            throw std::runtime_error(
                "Incomplete OTF generation: " + dir + file + "; select an earlier complete generation");
        }
    }
    if (manifest >> magic)
    {
        throw std::runtime_error("Trailing data in OTF manifest");
    }
}
// Called on the input root before STRU_restart is selected. The ordinary
// electronic read_file_dir remains available to the KS solver.
inline std::string resolve(const std::string &root)
{
    if (std::ifstream(root + "otf.manifest").good())
    {
        verify(root);
        return root;
    }
    std::ifstream current(root + "otf/CURRENT");
    std::string name;
    std::string extra;
    if (!(current >> name) || !safe_name(name, "gen-") || current >> extra)
    {
        throw std::runtime_error(
            "Missing/invalid otf/CURRENT in " + root + "; OTF restart requires a complete generation");
    }
    const std::string dir = root + "otf/checkpoints/" + name + "/";
    verify(dir);
    return dir;
}
} // namespace MdRestart
} // namespace ModuleIO
#endif
