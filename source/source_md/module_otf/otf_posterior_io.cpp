#include "otf_model.h"

#include "source_io/module_parameter/md_parameter.h"

#include <cmath>
#include <iomanip>
#include <istream>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ModuleMD
{
namespace Otf
{
void Posterior::save(std::ostream &out) const
{
    if (version_ && factor_.empty())
    {
        throw std::logic_error("Fast OTF fit has no Bayesian posterior");
    }
    out << columns_ << ' ' << version_ << ' ' << samples_ << ' ' << pending_ << ' ' << std::setprecision(17)
        << energy_offset_ << ' ' << prior_setting_ << ' ' << fitted_prior_ << " BAYES2 " << fitted_noise_ << ' '
        << observations_ << ' ' << target_norm_sq_ << ' ' << centered_ << ' ' << seed_.coefficient << ' '
        << seed_.observation;
    for (double scale : scales_)
    {
        out << ' ' << scale;
    }
    out << ' ' << fitted_regularization_ << ' ' << seed_.regularization << '\n';
    write_values(out, precision_);
    write_values(out, rhs_);
    write_values(out, factor_);
    write_values(out, weights_);
}

void Posterior::restore(std::istream &in)
{
    int n;
    if (!(in >> n >> version_ >> samples_ >> pending_ >> energy_offset_) || n != columns_ || version_ < 0 ||
        samples_ < 0 || pending_ < 0 || pending_ > samples_ || (version_ && samples_ == pending_) ||
        !std::isfinite(energy_offset_) || (!version_ && samples_ != pending_))
    {
        throw std::runtime_error("Invalid OTF posterior state");
    }
    std::string tail;
    std::getline(in, tail);
    std::istringstream metadata(tail);
    observations_ = samples_ ? -1 : 0; // Legacy payloads lack the target norm and row count.
    fitted_noise_ = 1;
    if (metadata >> std::ws && !metadata.eof())
    {
        std::string extra;
        if (!(metadata >> prior_setting_ >> fitted_prior_) || !std::isfinite(prior_setting_) || prior_setting_ < 0 ||
            !std::isfinite(fitted_prior_) || (version_ ? fitted_prior_ <= 0 : fitted_prior_ != 0) ||
            (version_ && prior_setting_ > 0 && fitted_prior_ != prior_setting_))
        {
            throw std::runtime_error("Invalid OTF prior state");
        }
        if (metadata >> extra)
        {
            if (extra != "BAYES2" ||
                !(metadata >> fitted_noise_ >> observations_ >> target_norm_sq_ >> centered_ >> seed_.coefficient >>
                    seed_.observation) ||
                !std::isfinite(fitted_noise_) || fitted_noise_ <= 0 || observations_ < -1 ||
                (observations_ >= 0 && observations_ < samples_ - pending_) || !std::isfinite(target_norm_sq_) ||
                target_norm_sq_ < 0 || !std::isfinite(seed_.coefficient) || seed_.coefficient <= 0 ||
                !std::isfinite(seed_.observation) || seed_.observation <= 0)
            {
                throw std::runtime_error("Invalid OTF evidence state");
            }
            for (double &scale : scales_)
            {
                if (!(metadata >> scale) || !(scale > 0) || !std::isfinite(scale))
                {
                    throw std::runtime_error("Invalid OTF observation scale");
                }
            }
            if (metadata >> std::ws && !metadata.eof() &&
                (!(metadata >> fitted_regularization_ >> seed_.regularization) ||
                    !std::isfinite(fitted_regularization_) || fitted_regularization_ < 0 ||
                    !std::isfinite(seed_.regularization) || seed_.regularization < 0 || metadata >> extra))
            {
                throw std::runtime_error("Invalid OTF regularization state");
            }
        }
    }
    else
    {
        // Old normal equations already include the fixed input prior (historical
        // default 1).
        prior_setting_ = settings_.md_otf_prior > 0 ? settings_.md_otf_prior : 1.0;
        fitted_prior_ = version_ ? prior_setting_ : 0;
    }
    read_values(in, precision_);
    read_values(in, rhs_);
    factor_.resize(version_ ? precision_.size() : 0);
    weights_.resize(version_ ? columns_ : 0);
    read_values(in, factor_);
    read_values(in, weights_);
    if (version_)
    {
        for (int i = 0; i < columns_; ++i)
        {
            if (!(factor_[static_cast<std::size_t>(i) * columns_ + i] > 0))
            {
                throw std::runtime_error("Invalid OTF Cholesky diagonal");
            }
        }
    }
}
} // namespace Otf
} // namespace ModuleMD
