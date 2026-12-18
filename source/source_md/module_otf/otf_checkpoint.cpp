#include "otf_checkpoint.h"

#include "otf_model.h"
#include "source_io/module_parameter/md_restart_generation.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace ModuleMD
{
namespace Otf
{
namespace
{
void directory(const std::string &name)
{
    struct stat s;
    if (::mkdir(name.c_str(), 0777) != 0 && (errno != EEXIST || ::stat(name.c_str(), &s) != 0 || !S_ISDIR(s.st_mode)))
    {
        throw std::runtime_error("Cannot create OTF directory: " + name);
    }
}

void sync_path(const std::string &name)
{
    const int fd = ::open(name.c_str(), O_RDONLY);
    if (fd < 0)
    {
        throw std::runtime_error("Cannot open for sync: " + name);
    }
    const int status = ::fsync(fd);
    const int closing = ::close(fd);
    if (status || closing)
    {
        throw std::runtime_error("Cannot sync: " + name);
    }
}

std::string unique_dir(const std::string &pattern)
{
    std::vector<char> path(pattern.begin(), pattern.end());
    path.push_back(0);
    if (!::mkdtemp(path.data()))
    {
        throw std::runtime_error("Cannot allocate OTF generation: " + pattern);
    }
    return path.data();
}

std::uint64_t geometry_hash(const std::vector<double> &g)
{
    // Canonicalize signed zero so the hash is consistent with equality.
    std::uint64_t h = ModuleIO::MdRestart::fnv_offset_basis;
    for (double v : g)
    {
        if (v == 0)
        {
            v = 0;
        }
        h = ModuleIO::MdRestart::digest(reinterpret_cast<const char *>(&v), sizeof(v), h);
    }
    return h;
}

std::vector<double> geometry_key(const std::vector<double> &g, const std::vector<int> &counts)
{
    std::vector<double> key(g);
    for (std::size_t i = 0; i < key.size(); ++i)
    {
        double x = key[i];
        if (i >= 9)
        {
            x -= std::floor(x);
        }
        x = std::round(x * 1.e10) / 1.e10;
        key[i] = (i >= 9 && x == 1.0) ? 0.0 : x;
    }
    std::size_t offset = 9;
    for (int n : counts)
    {
        std::vector<std::array<double, 3>> sites;
        for (int j = 0; j < n; ++j)
        {
            const std::size_t pos = offset + 3 * j;
            sites.push_back({{key.at(pos), key.at(pos + 1), key.at(pos + 2)}});
        }
        std::sort(sites.begin(), sites.end());
        for (const std::array<double, 3> &site : sites)
        {
            for (double value : site)
            {
                key[offset++] = value;
            }
        }
    }
    return key;
}

void save_label(std::ostream &out, const Label &sample)
{
    out << sample.step << '\n';
    write_values(out, sample.geometry);
    write_values(out, sample.values);
}

// The formatted MD restart structure can differ from the binary-equivalent training frame by rounding.
bool same_ordered_geometry(const std::vector<double> &a, const std::vector<double> &b)
{
    const double tolerance = 1.e-9; // angstrom
    if (a.size() != b.size() || a.size() < 9 || (a.size() - 9) % 3)
    {
        return false;
    }
    for (int j = 0; j < 9; ++j)
    {
        if (std::abs(a[j] - b[j]) > tolerance)
        {
            return false;
        }
    }
    for (std::size_t i = 9; i < a.size(); i += 3)
    {
        double df[3];
        for (int j = 0; j < 3; ++j)
        {
            const double x = a[i + j] - b[i + j];
            df[j] = x - std::round(x);
        }
        for (int j = 0; j < 3; ++j)
        {
            const double dx = df[0] * a[j] + df[1] * a[3 + j] + df[2] * a[6 + j];
            if (std::abs(dx) > tolerance)
            {
                return false;
            }
        }
    }
    return true;
}
} // namespace

bool TrainingStore::contains(const std::vector<double> &geometry) const
{
    using Iterator = decltype(index_)::const_iterator;
    const std::vector<double> key = geometry_key(geometry, counts_);
    const std::pair<Iterator, Iterator> matches = index_.equal_range(geometry_hash(key));
    for (Iterator it = matches.first; it != matches.second; ++it)
    {
        if (geometry_key(records_[it->second].geometry, counts_) == key)
        {
            return true;
        }
    }
    return std::any_of(
        records_.begin(), records_.end(),
        [&](const Label &sample) { return same_ordered_geometry(sample.geometry, geometry); });
}

void TrainingStore::add(Label sample)
{
    index_.emplace(geometry_hash(geometry_key(sample.geometry, counts_)), records_.size());
    records_.push_back(std::move(sample));
}

void TrainingStore::save(std::ostream &out) const
{
    out << records_.size() << '\n';
    for (const Label &s : records_)
    {
        save_label(out, s);
    }
}

void TrainingStore::restore(
    std::istream &in,
    int max_step,
    int atoms,
    int rows)
{
    restore(in, max_step, atoms, rows, 0);
}

void TrainingStore::restore(
    std::istream &in,
    int max_step,
    int atoms,
    int rows,
    int seed_count)
{
    int n;
    if (!(in >> n) || n < 0 || n > static_cast<long long>(max_step) + 1 + seed_count)
    {
        throw std::runtime_error("Invalid OTF label count");
    }
    long long previous = -static_cast<long long>(seed_count) - 1;
    for (int i = 0; i < n; ++i)
    {
        Label s;
        if (!(in >> s.step) || s.step <= previous || s.step > max_step)
        {
            throw std::runtime_error("Invalid OTF label step");
        }
        previous = s.step;
        s.geometry.resize(9 + 3 * static_cast<std::size_t>(atoms));
        s.values.resize(rows);
        read_values(in, s.geometry);
        read_values(in, s.values);
        // Previously accepted near-identical frames remain distinct historical labels when replaying a database.
        const std::vector<double> key = geometry_key(s.geometry, counts_);
        using Iterator = decltype(index_)::iterator;
        const std::pair<Iterator, Iterator> range = index_.equal_range(geometry_hash(key));
        for (Iterator it = range.first; it != range.second; ++it)
        {
            if (records_[it->second].geometry == s.geometry)
            {
                throw std::runtime_error("Duplicate OTF label geometry");
            }
        }
        add(std::move(s));
    }
}

std::string publish_bundle(
    const std::string &output, const std::vector<std::string> &files,
    const std::function<void(const std::string &)> &write)
{
    const std::string root = output + "otf";
    directory(root);
    directory(root + "/models");
    const std::string dir = unique_dir(root + "/models/model-XXXXXX");
    write(dir + "/");
    std::ofstream manifest(dir + "/otf.bundle");
    manifest << "ABACUS_OTF_BUNDLE 1\n";
    for (const std::string &name : files)
    {
        sync_path(dir + "/" + name);
        manifest << name << ' ' << ModuleIO::MdRestart::file_digest(dir + "/" + name) << '\n';
    }
    manifest.close();
    if (!manifest)
    {
        throw std::runtime_error("Cannot write OTF model manifest");
    }
    sync_path(dir + "/otf.bundle");
    sync_path(dir);
    sync_path(root + "/models");
    const std::string name = dir.substr(dir.find_last_of('/') + 1);
    const std::string temp = root + "/" + name + ".next";
    std::ofstream out(temp);
    out << name << '\n';
    out.close();
    if (!out)
    {
        throw std::runtime_error("Cannot write OTF model pointer");
    }
    sync_path(temp);
    if (std::rename(temp.c_str(), (root + "/MODEL").c_str()))
    {
        throw std::runtime_error("Cannot publish OTF model");
    }
    sync_path(root);
    return dir + "/";
}

void verify_bundle_file(const std::string &path)
{
    const std::size_t sep = path.find_last_of('/');
    const std::string dir = path.substr(0, sep + 1);
    const std::string file = path.substr(sep + 1);
    if (file == "training.otf" && std::ifstream(dir + "otf.manifest").good())
    {
        ModuleIO::MdRestart::verify(dir);
        std::ifstream header(dir + "otf.manifest");
        std::string magic;
        int version;
        if (!(header >> magic >> version) || version < 2 || version > 3)
        {
            throw std::runtime_error("Legacy generation has no verified OTF training database");
        }
        return;
    }
    std::ifstream manifest(dir + "otf.bundle");
    std::string tag;
    int version;
    if (!(manifest >> tag >> version) || tag != "ABACUS_OTF_BUNDLE" || version != 1)
    {
        throw std::runtime_error("Missing or invalid OTF model manifest: " + dir);
    }
    std::uint64_t digest;
    while (manifest >> tag >> digest)
    {
        if (tag == file && ModuleIO::MdRestart::file_digest(path) == digest)
        {
            return;
        }
    }
    throw std::runtime_error("Unverified OTF model file: " + path);
}

std::string new_trajectory(const std::string &output)
{
    const std::string dir = output + "otf";
    directory(dir);
    directory(dir + "/raw");
    const std::string path = unique_dir(dir + "/raw/run-XXXXXX");
    sync_path(dir + "/raw");
    sync_path(dir);
    sync_path(output);
    return path.substr(path.find_last_of('/') + 1);
}

void archive_label(
    const std::string &output,
    const std::string &run,
    std::uint64_t settings,
    const Label &s)
{
    const std::string root = output + "otf";
    const std::string dir = root + "/raw/" + run;
    directory(root);
    directory(root + "/raw");
    directory(dir);
    // A restart can branch from an older checkpoint. Preserve both labels.
    const std::string shard = unique_dir(dir + "/label-" + std::to_string(s.step) + "-XXXXXX");
    const std::string temp = shard + "/frame.tmp";
    const std::string path = shard + "/frame";
    std::ofstream out(temp);
    out << "ABACUS_OTF_LABEL 1 " << run << ' ' << settings << '\n';
    save_label(out, s);
    out.close();
    if (!out)
    {
        throw std::runtime_error("Writing raw OTF label failed: " + temp);
    }
    sync_path(temp);
    if (std::rename(temp.c_str(), path.c_str()))
    {
        throw std::runtime_error("Publishing raw OTF label failed");
    }
    sync_path(shard);
    sync_path(dir);
}

void report_uncommitted(
    const std::string &generation,
    const std::string &run,
    std::uint64_t settings,
    int last_step,
    std::ostream &log)
{
    const std::string path = generation + "../../raw/" + run + "/";
    DIR *handle = ::opendir(path.c_str());
    if (!handle)
    {
        if (errno != ENOENT && errno != ENOTDIR)
        {
            throw std::runtime_error("Cannot inspect raw OTF labels: " + path);
        }
        log << " OTF_ARCHIVE detached_generation=1 embedded_labels_restored=1\n";
        return;
    }
    std::unique_ptr<DIR, int (*)(DIR *)> entries(handle, ::closedir);
    while (const dirent *entry = ::readdir(entries.get()))
    {
        const std::string name(entry->d_name);
        if (!ModuleIO::MdRestart::safe_name(name, "label-"))
        {
            continue;
        }
        std::ifstream input(path + name + "/frame");
        std::string magic;
        std::string trajectory;
        std::uint64_t id = 0;
        int version = 0;
        int g = -1;
        if (!(input >> magic >> version >> trajectory >> id >> g) || magic != "ABACUS_OTF_LABEL" || version != 1 ||
            trajectory != run || id != settings || g < 0)
        {
            log << " OTF_UNCOMMITTED incomplete=" << path << name << '\n';
        }
        else if (g > last_step)
        {
            log << " OTF_UNCOMMITTED step=" << g + 1 << " archived=" << path << name << "/frame\n";
        }
    }
}

std::string new_generation(const std::string &output)
{
    const std::string root = output + "otf";
    directory(root);
    directory(root + "/checkpoints");
    return unique_dir(root + "/checkpoints/gen-XXXXXX") + "/";
}

void publish_generation(const std::string &output, const std::string &dir, int step)
{
    const std::string root = output + "otf/";
    const std::string prefix = root + "checkpoints/";
    const std::string name = dir.substr(prefix.size(), dir.size() - prefix.size() - 1);
    if (!ModuleIO::MdRestart::safe_name(name, "gen-"))
    {
        throw std::runtime_error("Invalid OTF generation name");
    }
    // Native writers use a one-based STRU comment and a zero-based MD restart step.
    std::ifstream stru(dir + "STRU_restart");
    std::ifstream integrator(dir + "Restart_md.txt");
    std::ifstream state(dir + "OTF_STATE");
    std::string marker;
    std::string md;
    std::string tag;
    std::string magic;
    std::string trajectory;
    std::uint64_t id;
    int stru_step;
    int restart_step;
    int model_step;
    int version;
    if (!(stru >> marker >> md >> tag >> stru_step) || marker != "#" || md != "MD" || tag != "step" ||
        stru_step != step + 1 || !(integrator >> restart_step) || restart_step != step ||
        !(state >> magic >> version >> trajectory >> id >> model_step) || magic != "ABACUS_OTF" ||
        (version < 1 || version > 3) || model_step != step)
    {
        throw std::runtime_error("Incomplete or mixed MD/OTF steps in new generation: " + dir);
    }
    std::ofstream manifest(dir + "otf.manifest");
    manifest << "ABACUS_OTF_GENERATION " << version << std::endl;
    std::vector<std::string> files{"STRU_restart", "Restart_md.txt", "OTF_STATE"};
    if (version >= 2)
    {
        files.push_back("training.otf");
    }
    for (const std::string &file : files)
    {
        sync_path(dir + file);
        manifest << file << ' ' << ModuleIO::MdRestart::file_digest(dir + file) << '\n';
    }
    manifest.close();
    if (!manifest)
    {
        throw std::runtime_error("Writing OTF manifest failed");
    }
    sync_path(dir + "otf.manifest");
    sync_path(dir);
    sync_path(prefix);
    const std::string temp = root + name + ".next";
    std::ofstream pointer(temp);
    pointer << name << '\n';
    pointer.close();
    if (!pointer)
    {
        throw std::runtime_error("Writing OTF checkpoint pointer failed");
    }
    sync_path(temp);
    if (std::rename(temp.c_str(), (root + "CURRENT").c_str()))
    {
        throw std::runtime_error("Publishing OTF checkpoint failed");
    }
    sync_path(root);
}
} // namespace Otf
} // namespace ModuleMD
