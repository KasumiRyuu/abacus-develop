#include "otf_basis.h"

#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/lapack_connector.h"

#include <algorithm>
#include <cmath>
#include <istream>
#include <limits>
#include <numeric>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>

namespace ModuleMD
{
namespace Otf
{
namespace
{
const double one = 1.0;
const double zero = 0.0;

double dot(const std::vector<double> &a, const std::vector<double> &b)
{
    if (a.size() != b.size())
    {
        throw std::runtime_error("Inconsistent OTF local descriptor widths");
    }
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

std::vector<double> unit(const Environment &env)
{
    const double norm = std::sqrt(dot(env.values, env.values));
    if (norm == 0)
    {
        return {};
    }
    if (!std::isfinite(norm))
    {
        throw std::runtime_error("Invalid OTF local descriptor norm");
    }
    std::vector<double> q = env.values;
    for (double &x : q)
    {
        x /= norm;
    }
    return q;
}

double kernel(const std::vector<double> &q, const std::vector<double> &r)
{
    const double x = dot(q, r);
    const double x2 = x * x;
    return x2 * x2;
}

// Eigenvectors of the local-reference Gram matrix occupy successive columns.
void diagonalize(
    const std::vector<Environment> &refs,
    const std::vector<int> &indices,
    std::vector<double> &vectors,
    std::vector<double> &eigen)
{
    if (indices.empty() || indices.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / 3))
    {
        throw std::runtime_error("Invalid OTF local kernel matrix size");
    }
    const int n = static_cast<int>(indices.size());
    vectors.resize(static_cast<std::size_t>(n) * n);
    eigen.resize(n);
    const int width = static_cast<int>(refs[indices.front()].values.size());
    std::vector<double> descriptors;
    descriptors.reserve(static_cast<std::size_t>(width) * n);
    for (int j : indices)
    {
        const std::vector<double> &q = refs[j].values;
        if (q.size() != static_cast<std::size_t>(width))
        {
            throw std::runtime_error("Inconsistent OTF local reference widths");
        }
        descriptors.insert(descriptors.end(), q.begin(), q.end());
    }
    dsyrk_("U", "T", &n, &width, &one, descriptors.data(), &width, &zero, vectors.data(), &n);
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i <= j; ++i)
        {
            double &s = vectors[static_cast<std::size_t>(j) * n + i];
            s *= s;
            s *= s;
        }
    }
    double query;
    int info;
    int work_size = -1;
    dsyev_("V", "U", &n, vectors.data(), &n, eigen.data(), &query, &work_size, &info);
    if (info || !(query >= 1 && query < std::numeric_limits<int>::max()))
    {
        throw std::runtime_error("Invalid OTF local kernel eigensolver workspace");
    }
    work_size = static_cast<int>(query);
    std::vector<double> work(work_size);
    dsyev_("V", "U", &n, vectors.data(), &n, eigen.data(), work.data(), &work_size, &info);
    if (info || !finite_values(eigen) || !(eigen.back() > 0))
    {
        throw std::runtime_error("OTF local kernel eigensolver failed");
    }
}
} // namespace

void ReferenceSpace::select(const std::vector<Environment> &centers, int limit, double tolerance)
{
    if (limit < 1 || !(tolerance > 0 && tolerance < 1))
    {
        throw std::invalid_argument("Invalid OTF local reference selection settings");
    }
    std::map<int, std::vector<Environment>> by_species;
    std::map<int, std::set<std::vector<double>>> seen;
    for (const Environment &env : centers)
    {
        std::vector<double> q = unit(env);
        if (q.empty())
        {
            continue; // No radial or angular density around this center.
        }
        if (seen[env.first].insert(q).second)
        {
            by_species[env.first].push_back({env.first, std::move(q)});
        }
    }
    std::vector<Environment> retained;
    for (std::map<int, std::vector<Environment>>::value_type &entry : by_species)
    {
        std::vector<Environment> &pool = entry.second;
        const int n = static_cast<int>(pool.size());
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::vector<double> vec;
        std::vector<double> eig;
        diagonalize(pool, order, vec, eig);
        const int low = std::lower_bound(eig.begin(), eig.end(), tolerance * eig.back()) - eig.begin();
        const int discard = std::max(low, n - limit);
        if (discard)
        {
            // Rows with high leverage in the low-eigenvalue subspace are redundant.
            // Include at least the smallest eigenvector for the capacity-only case.
            std::vector<double> score(n);
            for (int j = 0; j < std::max(1, low); ++j)
            {
                for (int i = 0; i < n; ++i)
                {
                    const double v = vec[static_cast<std::size_t>(j) * n + i];
                    score[i] += v * v;
                }
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] < score[b]; });
            order.resize(n - discard);
            std::sort(order.begin(), order.end());
        }
        for (int i : order)
        {
            retained.push_back(std::move(pool[i]));
        }
    }
    references_.swap(retained);
    metrics_.clear();
    legacy_ = false;
}

bool ReferenceSpace::sufficient(int species, int minimum) const
{
    std::map<int, int> counts;
    for (const Environment &q : references_)
    {
        ++counts[q.first];
    }
    return static_cast<int>(counts.size()) == species &&
           std::all_of(
               counts.begin(), counts.end(),
               [minimum](const std::pair<const int, int> &p) { return p.second >= minimum; });
}

std::vector<double> ReferenceSpace::atom_spilling(const std::vector<Environment> &centers) const
{
    if (metrics_.empty())
    {
        for (int i = 0; i < size(); ++i)
        {
            metrics_[references_[i].first].indices.push_back(i);
        }
        for (std::map<int, Metric>::value_type &entry : metrics_)
        {
            Metric &metric = entry.second;
            if (!legacy_)
            {
                diagonalize(references_, metric.indices, metric.vectors, metric.eigenvalues);
            }
        }
    }
    std::vector<double> result;
    result.reserve(centers.size());
    for (const Environment &env : centers)
    {
        const std::map<int, Metric>::const_iterator it = metrics_.find(env.first);
        if (it == metrics_.end())
        {
            result.push_back(1);
            continue;
        }
        const std::vector<double> q = unit(env);
        if (q.empty())
        {
            result.push_back(1);
            continue;
        }
        const Metric &m = it->second;
        std::vector<double> k;
        for (int i : m.indices)
        {
            const std::vector<double> &r = references_[i].values;
            k.push_back(legacy_ ? dot(q, r) : kernel(q, r));
        }
        double explained = 0;
        if (legacy_)
        {
            explained = dot(k, k);
        }
        else
        {
            for (std::size_t j = 0; j < k.size(); ++j)
            {
                if (m.eigenvalues[j] > m.eigenvalues.back() * k.size() * std::numeric_limits<double>::epsilon())
                {
                    const double a = std::inner_product(k.begin(), k.end(), m.vectors.begin() + j * k.size(), 0.0);
                    explained += a * a / m.eigenvalues[j];
                }
            }
        }
        result.push_back(std::min(1.0, std::abs(1.0 - explained)));
    }
    return result;
}

double ReferenceSpace::spilling(const std::vector<Environment> &centers) const
{
    const std::vector<double> scores = atom_spilling(centers);
    return scores.empty() ? 0 : *std::max_element(scores.begin(), scores.end());
}

Design ReferenceSpace::project(const Design &raw) const
{
    Design selected(raw.atoms, 1 + size(), raw.stress);
    selected.row(0)[0] = raw.row(0)[0];
    if (legacy_)
    {
        for (int row = 0; row < raw.rows; ++row)
        {
            for (int j = 0; j < size(); ++j)
            {
                const Environment &q = references_[j];
                selected.row(row)[j + 1] =
                    std::inner_product(q.values.begin(), q.values.end(), raw.row(row) + q.first, 0.0);
            }
        }
        return selected;
    }
    if (raw.environments.size() != static_cast<std::size_t>(raw.atoms) ||
        raw.derivatives.size() != raw.environments.size())
    {
        throw std::invalid_argument("Missing atom-resolved OTF descriptors or derivatives");
    }
    std::map<int, std::vector<int>> groups;
    for (int j = 0; j < size(); ++j)
    {
        groups[references_[j].first].push_back(j);
    }
    std::vector<double> gradients;
    std::vector<double> derivatives;
    std::vector<double> product;
    for (int i = 0; i < raw.atoms; ++i)
    {
        const Environment &env = raw.environments[i];
        const std::map<int, std::vector<int>>::const_iterator group = groups.find(env.first);
        if (group == groups.end())
        {
            continue;
        }
        const std::vector<int> &indices = group->second;
        const int count = static_cast<int>(indices.size());
        const std::vector<double> q = unit(env);
        if (q.empty())
        {
            continue;
        }
        const double norm = std::sqrt(dot(env.values, env.values));
        const int width = static_cast<int>(q.size());
        gradients.resize(q.size() * count);
        for (int j = 0; j < count; ++j)
        {
            const Environment &ref = references_[indices[j]];
            const double s = dot(q, ref.values);
            const double cube = s * s * s;
            selected.row(0)[indices[j] + 1] += s * cube;
            double *grad = gradients.data() + static_cast<std::size_t>(j) * width;
            for (std::size_t k = 0; k < q.size(); ++k)
            {
                grad[k] = 4 * cube * (ref.values[k] - s * q[k]) / norm;
            }
        }
        const std::map<int, std::vector<double>> &rows = raw.derivatives[i];
        const int nrows = static_cast<int>(rows.size());
        if (nrows)
        {
            // Multiply all sparse coordinate/strain derivatives by all local kernel gradients in one BLAS block.
            derivatives.clear();
            derivatives.reserve(q.size() * nrows);
            for (const std::map<int, std::vector<double>>::value_type &row : rows)
            {
                if (row.second.size() != q.size() || row.first < 1 || row.first >= selected.rows)
                {
                    throw std::runtime_error("Invalid OTF local derivative row");
                }
                derivatives.insert(derivatives.end(), row.second.begin(), row.second.end());
            }
            product.resize(static_cast<std::size_t>(nrows) * count);
            dgemm_(
                "T", "N", &count, &nrows, &width, &one, gradients.data(), &width, derivatives.data(), &width, &zero,
                product.data(), &count);
            const double *next = product.data();
            for (const std::map<int, std::vector<double>>::value_type &row : rows)
            {
                for (int j : indices)
                {
                    selected.row(row.first)[j + 1] += *next++;
                }
            }
        }
    }
    return selected;
}

std::vector<double> ReferenceSpace::expand(const std::vector<double> &w, int columns) const
{
    if (!legacy_ || w.size() != references_.size() + 1)
    {
        throw std::runtime_error("Only a legacy linear OTF basis can be expanded into SNAP coefficients");
    }
    std::vector<double> linear(columns);
    linear[0] = w[0];
    for (int i = 0; i < size(); ++i)
    {
        const Environment &q = references_[i];
        for (std::size_t j = 0; j < q.values.size(); ++j)
        {
            linear.at(q.first + j) += w[i + 1] * q.values[j];
        }
    }
    return linear;
}

void ReferenceSpace::save(std::ostream &out) const
{
    if (!legacy_)
    {
        out << "KERNEL4 ";
    }
    out << size() << '\n';
    for (const Environment &q : references_)
    {
        out << q.first << '\n';
        write_values(out, q.values);
    }
}

void ReferenceSpace::restore(
    std::istream &in,
    int columns,
    int species,
    int limit)
{
    std::string tag;
    int total = -1;
    if (!(in >> tag))
    {
        throw std::runtime_error("Missing OTF local reference basis");
    }
    legacy_ = tag != "KERNEL4";
    if (legacy_)
    {
        std::size_t consumed = 0;
        total = std::stoi(tag, &consumed);
        if (consumed != tag.size() || total > columns - 1)
        {
            throw std::runtime_error("Invalid legacy OTF linear basis size");
        }
    }
    else
    {
        in >> total;
    }
    if (!in || species <= 0 || columns <= 1 || (columns - 1) % species || total < 0 ||
        (limit >= 0 && total > static_cast<long long>(species) * limit))
    {
        throw std::runtime_error("Invalid OTF local reference count");
    }
    const int width = (columns - 1) / species;
    std::map<int, int> counts;
    references_.clear();
    metrics_.clear();
    for (int i = 0; i < total; ++i)
    {
        Environment q{};
        if (!(in >> q.first) || q.first < 1 || q.first > columns - width || (q.first - 1) % width ||
            (limit >= 0 && ++counts[q.first] > limit))
        {
            throw std::runtime_error("Invalid OTF local reference species");
        }
        q.values.resize(width);
        read_values(in, q.values);
        if (std::abs(dot(q.values, q.values) - 1) > 1.e-8)
        {
            throw std::runtime_error("Invalid OTF local reference norm");
        }
        if (legacy_)
        {
            for (const Environment &previous : references_)
            {
                if (previous.first == q.first && std::abs(dot(previous.values, q.values)) > 1.e-8)
                {
                    throw std::runtime_error("Nonorthogonal legacy OTF reference directions");
                }
            }
        }
        references_.push_back(std::move(q));
    }
}
} // namespace Otf
} // namespace ModuleMD
