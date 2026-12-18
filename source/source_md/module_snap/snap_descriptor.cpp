#include "snap_descriptor.h"

#include "source_base/constants.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ModuleMD
{
namespace SNAP
{

DescriptorEvaluator::DescriptorEvaluator(const ModelParameters &parameters)
    : parameters_(parameters), cg_table_(parameters.twojmax), u_size_(0)
{
    std::string error;
    if (!parameters_.valid(error))
    {
        throw std::invalid_argument(error);
    }

    u_block_.resize(static_cast<std::size_t>(parameters_.twojmax + 1), 0);
    for (int j = 0; j <= parameters_.twojmax; ++j)
    {
        u_block_[j] = u_size_;
        u_size_ += static_cast<std::size_t>((j + 1) * (j + 1));
    }
    init_root_factors();

    for (int j1 = 0; j1 <= parameters_.twojmax; ++j1)
    {
        for (int j2 = 0; j2 <= j1; ++j2)
        {
            for (int j = j1 - j2; j <= std::min(parameters_.twojmax, j1 + j2); j += 2)
            {
                if (j >= j1)
                {
                    BispectrumIndex index;
                    index.j1 = j1;
                    index.j2 = j2;
                    index.j = j;
                    // The same Clebsch-Gordan weights enter both magnetic indices
                    // of each contraction. Only m1 + m2 == m can contribute.
                    index.couplings.resize(j + 1);
                    for (int ma = 0; ma <= j; ++ma)
                    {
                        const int m = 2 * ma - j;
                        for (int a = 0; a <= j1; ++a)
                        {
                            const int m1 = 2 * a - j1;
                            const int m2 = m - m1;
                            if (m2 < -j2 || m2 > j2)
                            {
                                continue;
                            }
                            const double weight = cg_table_.coefficient(j1, m1, j2, m2, j, m);
                            if (weight != 0.0)
                            {
                                index.couplings[ma].push_back({a, (m2 + j2) / 2, weight});
                            }
                        }
                    }
                    bispectrum_indices_.push_back(std::move(index));
                }
            }
        }
    }
}

void DescriptorEvaluator::init_root_factors()
{
    const int dimension = parameters_.twojmax + 1;
    root_factors_.assign(static_cast<std::size_t>(dimension * dimension), 0.0);
    for (int p = 1; p <= parameters_.twojmax; ++p)
    {
        for (int q = 1; q <= parameters_.twojmax; ++q)
        {
            root_factors_[p * dimension + q] = std::sqrt(static_cast<double>(p) / q);
        }
    }
}

std::size_t DescriptorEvaluator::u_index(const int j, const int ma, const int mb) const
{
    return u_block_[j] + static_cast<std::size_t>(mb * (j + 1) + ma);
}

DescriptorEvaluator::SwitchValue DescriptorEvaluator::switching(
    const double distance, const Neighbor &neighbor, const double cutoff_radius) const
{
    SwitchValue result;
    result.value = 1.0;
    result.derivative = 0.0;
    if (distance >= cutoff_radius)
    {
        result.value = 0.0;
        return result;
    }
    if (parameters_.switch_flag && distance > parameters_.rmin)
    {
        const double angle_scale = ModuleBase::PI / (cutoff_radius - parameters_.rmin);
        const double angle = (distance - parameters_.rmin) * angle_scale;
        result.value = 0.5 * (std::cos(angle) + 1.0);
        result.derivative = -0.5 * std::sin(angle) * angle_scale;
    }
    if (parameters_.switchinner_flag)
    {
        const double inner_start = neighbor.sinner - neighbor.dinner;
        const double inner_end = neighbor.sinner + neighbor.dinner;
        if (distance <= inner_start)
        {
            result.value = 0.0;
            result.derivative = 0.0;
        }
        else if (distance < inner_end)
        {
            const double angle_scale = 0.5 * ModuleBase::PI / neighbor.dinner;
            const double angle = (distance - inner_start) * angle_scale;
            const double inner_value = 0.5 * (1.0 - std::cos(angle));
            const double inner_derivative = 0.5 * std::sin(angle) * angle_scale;
            result.derivative = result.derivative * inner_value + result.value * inner_derivative;
            result.value *= inner_value;
        }
    }
    return result;
}

std::vector<std::complex<double>> DescriptorEvaluator::compute_u(const Neighbor &neighbor) const
{
    const double rsq = neighbor.x * neighbor.x + neighbor.y * neighbor.y + neighbor.z * neighbor.z;
    const double distance = std::sqrt(rsq);
    const double cutoff_radius = neighbor.cutoff_radius > 0.0 ? neighbor.cutoff_radius : parameters_.rcut;
    std::vector<std::complex<double>> result(u_size_, std::complex<double>(0.0, 0.0));
    if (rsq == 0.0 || switching(distance, neighbor, cutoff_radius).value == 0.0)
    {
        return result;
    }
    if (distance <= parameters_.rmin)
    {
        throw std::domain_error("SNAP neighbor distance must be greater than rmin0.");
    }

    const double theta0 =
        (distance - parameters_.rmin) * parameters_.rfac0 * ModuleBase::PI / (cutoff_radius - parameters_.rmin);
    const double z0 = distance / std::tan(theta0);
    const double r0inv = 1.0 / std::sqrt(rsq + z0 * z0);
    const double ar = r0inv * z0;
    const double ai = -r0inv * neighbor.z;
    const double br = r0inv * neighbor.y;
    const double bi = -r0inv * neighbor.x;
    const int dimension = parameters_.twojmax + 1;

    result[0] = std::complex<double>(1.0, 0.0);
    for (int j = 1; j <= parameters_.twojmax; ++j)
    {
        for (int mb = 0; 2 * mb <= j; ++mb)
        {
            result[u_index(j, 0, mb)] = std::complex<double>(0.0, 0.0);
            for (int ma = 0; ma < j; ++ma)
            {
                const std::size_t current = u_index(j, ma, mb);
                const std::size_t previous = u_index(j - 1, ma, mb);
                const double first_root = root_factors_[(j - ma) * dimension + (j - mb)];
                const double second_root = root_factors_[(ma + 1) * dimension + (j - mb)];
                result[current] += first_root * std::complex<double>(ar, -ai) * result[previous];
                result[current + 1] = -second_root * std::complex<double>(br, -bi) * result[previous];
            }
        }

        for (int mb = 0; 2 * mb <= j; ++mb)
        {
            for (int ma = 0; ma <= j; ++ma)
            {
                const std::size_t left = u_index(j, ma, mb);
                const std::size_t right = u_index(j, j - ma, j - mb);
                const double sign = ((ma - mb) % 2 == 0) ? 1.0 : -1.0;
                result[right] = sign * std::conj(result[left]);
            }
        }
    }
    return result;
}

std::vector<std::complex<double>> DescriptorEvaluator::accumulate_u(
    const std::vector<Neighbor> &neighbors, const std::size_t central_element) const
{
    const std::size_t channels = channel_count();
    const std::size_t self_channel = parameters_.chem_flag ? central_element : 0;
    if (self_channel >= channels)
    {
        throw std::out_of_range("SNAP central element is outside the descriptor channels.");
    }
    std::vector<std::complex<double>> result(channels * u_size_, std::complex<double>(0.0, 0.0));
    for (std::size_t channel = 0; channel < channels; ++channel)
    {
        if (channel != self_channel && !parameters_.wselfall_flag)
        {
            continue;
        }
        for (int j = 0; j <= parameters_.twojmax; ++j)
        {
            for (int ma = 0; ma <= j; ++ma)
            {
                result[channel * u_size_ + u_index(j, ma, ma)] = parameters_.wself;
            }
        }
    }

    for (std::size_t index = 0; index < neighbors.size(); ++index)
    {
        const Neighbor &neighbor = neighbors[index];
        const std::size_t channel = parameters_.chem_flag ? neighbor.element_index : 0;
        if (channel >= channels)
        {
            throw std::out_of_range("SNAP neighbor element is outside the descriptor channels.");
        }
        const double distance = std::sqrt(neighbor.x * neighbor.x + neighbor.y * neighbor.y + neighbor.z * neighbor.z);
        const double cutoff_radius = neighbor.cutoff_radius > 0.0 ? neighbor.cutoff_radius : parameters_.rcut;
        const double scale = switching(distance, neighbor, cutoff_radius).value * neighbor.weight;
        if (scale == 0.0)
        {
            continue;
        }
        const std::vector<std::complex<double>> one_neighbor = compute_u(neighbor);
        const std::size_t offset = channel * u_size_;
        for (std::size_t i = 0; i < one_neighbor.size(); ++i)
        {
            result[offset + i] += scale * one_neighbor[i];
        }
    }
    return result;
}

std::vector<double> DescriptorEvaluator::compute_bispectrum(const std::vector<std::complex<double>> &u) const
{
    const std::size_t channels = channel_count();
    if (u.size() != channels * u_size_)
    {
        throw std::invalid_argument("SNAP u array has an unexpected size.");
    }
    const std::size_t bispectrum_size = bispectrum_indices_.size();
    std::vector<double> result(channels * channels * channels * bispectrum_size, 0.0);
    const auto compute_one = [this, &u](
                                 const std::size_t first_channel, const std::size_t second_channel,
                                 const std::size_t third_channel, const std::size_t bispectrum_index)
    {
        const BispectrumIndex &index = bispectrum_indices_[bispectrum_index];
        const std::size_t first_offset = first_channel * u_size_;
        const std::size_t second_offset = second_channel * u_size_;
        const std::size_t third_offset = third_channel * u_size_;
        const auto compute_z = [this, &u, &index, first_offset, second_offset](const int ma, const int mb)
        {
            std::complex<double> z(0.0, 0.0);
            for (const Coupling &a : index.couplings[ma])
            {
                for (const Coupling &b : index.couplings[mb])
                {
                    z += a.coefficient * b.coefficient * u[first_offset + u_index(index.j1, a.first, b.first)] *
                         u[second_offset + u_index(index.j2, a.second, b.second)];
                }
            }
            return z;
        };
        std::complex<double> value(0.0, 0.0);
        for (int mb = 0; 2 * mb < index.j; ++mb)
        {
            for (int ma = 0; ma <= index.j; ++ma)
            {
                value += std::conj(u[third_offset + u_index(index.j, ma, mb)]) * compute_z(ma, mb);
            }
        }
        if (index.j % 2 == 0)
        {
            const int mb = index.j / 2;
            for (int ma = 0; ma < mb; ++ma)
            {
                value += std::conj(u[third_offset + u_index(index.j, ma, mb)]) * compute_z(ma, mb);
            }
            value += 0.5 * std::conj(u[third_offset + u_index(index.j, mb, mb)]) * compute_z(mb, mb);
        }
        return 2.0 * value.real() / (parameters_.bnorm_flag ? index.j + 1.0 : 1.0);
    };
    for (std::size_t first_channel = 0; first_channel < channels; ++first_channel)
    {
        for (std::size_t second_channel = 0; second_channel < channels; ++second_channel)
        {
            for (std::size_t third_channel = 0; third_channel < channels; ++third_channel)
            {
                const std::size_t triple = (first_channel * channels + second_channel) * channels + third_channel;
                for (std::size_t ib = 0; ib < bispectrum_size; ++ib)
                {
                    result[triple * bispectrum_size + ib] =
                        compute_one(first_channel, second_channel, third_channel, ib);
                }
            }
        }
    }
    return result;
}

std::vector<double> DescriptorEvaluator::compute_bispectrum_derivative(
    const std::vector<std::complex<double>> &u, const std::vector<std::complex<double>> &du) const
{
    const std::size_t channels = channel_count();
    if (u.size() != channels * u_size_ || du.size() != channels * u_size_)
    {
        throw std::invalid_argument("SNAP u derivative array has an unexpected size.");
    }
    const std::size_t bispectrum_size = bispectrum_indices_.size();
    std::vector<double> result(channels * channels * channels * bispectrum_size, 0.0);
    const auto compute_one = [this, &u, &du](
                                 const std::size_t first_channel, const std::size_t second_channel,
                                 const std::size_t third_channel, const std::size_t bispectrum_index)
    {
        const BispectrumIndex &index = bispectrum_indices_[bispectrum_index];
        const std::size_t first_offset = first_channel * u_size_;
        const std::size_t second_offset = second_channel * u_size_;
        const std::size_t third_offset = third_channel * u_size_;
        const auto compute_z = [this, &u, &du, &index, first_offset, second_offset](
                                   const int ma, const int mb, std::complex<double> &z, std::complex<double> &dz)
        {
            z = std::complex<double>(0.0, 0.0);
            dz = std::complex<double>(0.0, 0.0);
            for (const Coupling &a : index.couplings[ma])
            {
                for (const Coupling &b : index.couplings[mb])
                {
                    const double coefficient = a.coefficient * b.coefficient;
                    const std::size_t first = first_offset + u_index(index.j1, a.first, b.first);
                    const std::size_t second = second_offset + u_index(index.j2, a.second, b.second);
                    z += coefficient * u[first] * u[second];
                    dz += coefficient * (du[first] * u[second] + u[first] * du[second]);
                }
            }
        };
        std::complex<double> derivative(0.0, 0.0);
        for (int mb = 0; 2 * mb < index.j; ++mb)
        {
            for (int ma = 0; ma <= index.j; ++ma)
            {
                std::complex<double> z(0.0, 0.0);
                std::complex<double> dz(0.0, 0.0);
                compute_z(ma, mb, z, dz);
                const std::complex<double> du3 = du[third_offset + u_index(index.j, ma, mb)];
                derivative += std::conj(du3) * z + std::conj(u[third_offset + u_index(index.j, ma, mb)]) * dz;
            }
        }
        if (index.j % 2 == 0)
        {
            const int mb = index.j / 2;
            for (int ma = 0; ma < mb; ++ma)
            {
                std::complex<double> z(0.0, 0.0);
                std::complex<double> dz(0.0, 0.0);
                compute_z(ma, mb, z, dz);
                const std::complex<double> du3 = du[third_offset + u_index(index.j, ma, mb)];
                derivative += std::conj(du3) * z + std::conj(u[third_offset + u_index(index.j, ma, mb)]) * dz;
            }
            std::complex<double> z(0.0, 0.0);
            std::complex<double> dz(0.0, 0.0);
            compute_z(mb, mb, z, dz);
            const std::complex<double> du3 = du[third_offset + u_index(index.j, mb, mb)];
            derivative += 0.5 * (std::conj(du3) * z + std::conj(u[third_offset + u_index(index.j, mb, mb)]) * dz);
        }
        return 2.0 * derivative.real() / (parameters_.bnorm_flag ? index.j + 1.0 : 1.0);
    };
    for (std::size_t first_channel = 0; first_channel < channels; ++first_channel)
    {
        for (std::size_t second_channel = 0; second_channel < channels; ++second_channel)
        {
            for (std::size_t third_channel = 0; third_channel < channels; ++third_channel)
            {
                const std::size_t triple = (first_channel * channels + second_channel) * channels + third_channel;
                for (std::size_t ib = 0; ib < bispectrum_size; ++ib)
                {
                    result[triple * bispectrum_size + ib] =
                        compute_one(first_channel, second_channel, third_channel, ib);
                }
            }
        }
    }
    return result;
}

std::vector<double> DescriptorEvaluator::neighbor_derivative(
    const std::vector<std::complex<double>> &u, const Neighbor &neighbor, int axis) const
{
    const UWithDerivative single = compute_u_with_derivative(neighbor, axis);
    const std::size_t offset = parameters_.chem_flag ? neighbor.element_index * u_size() : 0;
    std::vector<std::complex<double>> du(u.size());
    if (offset > du.size() || single.derivatives.size() > du.size() - offset)
    {
        throw std::invalid_argument("SNAP derivative channel outside descriptor");
    }
    std::copy(single.derivatives.begin(), single.derivatives.end(), du.begin() + offset);
    return compute_bispectrum_derivative(u, du);
}

} // namespace SNAP
} // namespace ModuleMD
