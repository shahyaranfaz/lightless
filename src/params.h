#ifndef LIGHTLESS_PARAMS_H
#define LIGHTLESS_PARAMS_H

#include "net.h"

#include <concepts>
#include <cstddef>
#include <span>
#include <vector>

namespace lightless {

// Where each section starts in the flat array below. The feature weights come first.
inline constexpr size_t FACTORISER_START = INPUTS * HIDDEN;
inline constexpr size_t FEATURE_BIAS_START = FACTORISER_START + PLANES * HIDDEN;
inline constexpr size_t OUTPUT_WEIGHTS_START = FEATURE_BIAS_START + HIDDEN;
inline constexpr size_t OUTPUT_BIAS_START = OUTPUT_WEIGHTS_START + OUTPUT_WEIGHTS;
inline constexpr size_t PARAM_COUNT = OUTPUT_BIAS_START + 1;

// Every trainable number, in one flat array (6,686,209 indices)
//
// Gradients and optimiser state use the same layout, so the optimiser is a single
// loop and a checkpoint is a single write. The named views below slice it up.
//
// The effective weight of feature f is weight[f] + factoriser[f % PLANES]. The
// factoriser is shared by all 16 king buckets, so what the net learns with the king
// on one square helps on the others. It disappears on export.
template <std::floating_point T> class Params {
  public:
    Params() : values(PARAM_COUNT) {}

    // Starts training from a finished net, with the factoriser at zero.
    explicit Params(const QuantisedNet &net);

    // "this auto &self" (C++23) makes one function serve both kinds of Params: a const one
    // gives a read-only span, any other a writable one.
    auto weight(this auto &self) {
        return std::span(self.values).first(INPUTS * HIDDEN);
    }

    auto factoriser(this auto &self) {
        return std::span(self.values).subspan(FACTORISER_START, PLANES * HIDDEN);
    }

    auto feature_bias(this auto &self) {
        return std::span(self.values).subspan(FEATURE_BIAS_START, HIDDEN);
    }

    auto output_weights(this auto &self) {
        return std::span(self.values).subspan(OUTPUT_WEIGHTS_START, OUTPUT_WEIGHTS);
    }

    auto &output_bias(this auto &self) {
        return self.values[OUTPUT_BIAS_START];
    }

    std::vector<T> values;
};

// Rounds to the integers the engine uses, half to even. The training forward pass and
// the exporter both call this, so the net being trained is the net that gets shipped.
// Throws std::runtime_error if a value does not fit its file type.
template <std::floating_point T> QuantisedNet quantise(const Params<T> &params);

// Keeps every effective feature weight within +-0.99 by adjusting the per-bucket part.
// The recipe runs this at the end of an epoch and before saving, not on every step.
template <std::floating_point T> void clip_feature_weights(Params<T> &params);

} // namespace lightless

#endif // LIGHTLESS_PARAMS_H
