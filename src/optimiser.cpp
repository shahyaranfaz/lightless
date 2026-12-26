#include "optimiser.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace lightless {

double OneCycle::rate(int64_t step) const {
    const auto cosine = [](double from, double to, double progress) {
        return to + (from - to) / 2 * (1 + std::cos(std::numbers::pi * progress));
    };
    const double start_rate = max_rate / start_divisor;
    const double final_rate = start_rate / final_divisor;
    const double last = static_cast<double>(total_steps) - 1;
    const double peak = warmup_share * static_cast<double>(total_steps) - 1;
    const double now = std::min(static_cast<double>(step), last);

    // A very short run can have no warm-up at all, and then peak is 0 or less.
    if (peak > 0 && now <= peak) return cosine(start_rate, max_rate, now / peak);
    return cosine(max_rate, final_rate, (now - peak) / (last - peak));
}

template <std::floating_point T> double clip_gradient(Params<T> &gradient, double max_norm) {
    double sum = 0;
    for (const T g : gradient.values)
        sum += static_cast<double>(g) * static_cast<double>(g);
    const double norm = std::sqrt(sum);

    const double scale = max_norm / (norm + 1e-6);
    if (scale < 1)
        for (T &g : gradient.values)
            g *= T(scale);
    return norm;
}

template <std::floating_point T> void RangerLite<T>::step(Params<T> &params, const Params<T> &gradient, double rate) {
    constexpr double BETA1 = 0.9;
    constexpr double BETA2 = 0.999;
    constexpr int MERGE_EVERY = 5;

    ++steps;
    Params<T> &active = momentum[steps % 2];
    const Params<T> &other = momentum[(steps + 1) % 2];

    // The averages start at zero, so early on they are too small. These undo that. Each
    // momentum is updated every second step, so it decays by BETA1 squared each time.
    const double variance_correction = 1 - std::pow(BETA2, static_cast<double>(steps));
    const double momentum_correction = 1 - std::pow(BETA1, static_cast<double>((steps + 1) / 2 * 2));

    const T keep_variance = T(BETA2);
    const T add_variance = T(1 - BETA2);
    const T keep_momentum = T(BETA1 * BETA1);
    const T add_momentum = T(1 - BETA1 * BETA1);
    const T variance_root = T(std::sqrt(variance_correction));
    const T step_size = T(rate / momentum_correction);
    const T noise_norm = T(1 / std::sqrt(5.0)); // length of (2, -1)
    const T epsilon = T(1e-7);
    const bool merge = steps % MERGE_EVERY == 0;

    for (size_t i = 0; i < params.values.size(); ++i) {
        const T g = gradient.values[i];
        T &v = variance.values[i];
        T &m = active.values[i];
        T &w = params.values[i];

        v = v * keep_variance + add_variance * g * g;
        m = m * keep_momentum + add_momentum * g;
        const T direction = (2 * m - other.values[i]) * noise_norm;
        w -= step_size * direction / (std::sqrt(v) / variance_root + epsilon);

        if (merge) {
            w = (w + slow.values[i]) / 2;
            slow.values[i] = w;
        }
    }
}

template double clip_gradient(Params<float> &, double);
template double clip_gradient(Params<double> &, double);
template class RangerLite<float>;
template class RangerLite<double>;

} // namespace lightless
