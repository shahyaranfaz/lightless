#ifndef LIGHTLESS_NET_H
#define LIGHTLESS_NET_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lightless {

// Shape of KB16x512-L, the only net lightless trains.
inline constexpr size_t KING_BUCKETS = 16;
inline constexpr size_t PLANES = 768; // 2 colours x 6 piece types x 64 squares
inline constexpr size_t INPUTS = KING_BUCKETS * PLANES;
inline constexpr size_t HIDDEN = 512;
inline constexpr size_t OUTPUT_WEIGHTS = 2 * HIDDEN; // side to move first, then the other side
inline constexpr size_t MAX_PIECES = 32;

// One step of an accumulator or a weight is 1/255. The output bias is added to a
// product of two such values, so one step of it is 1/255^2.
inline constexpr int UNIT = 255;
inline constexpr int UNIT_SQUARED = UNIT * UNIT;
inline constexpr int SCORE_SCALE = 400;

inline constexpr size_t NET_FILE_BYTES = 12'586'000;

// The integers stored in a v3 .nnue file, which are also what the forward pass uses.
class QuantisedNet {
  public:
    std::vector<int16_t> feature_weights; // [INPUTS][HIDDEN]
    std::vector<int16_t> feature_bias;    // [HIDDEN]
    std::vector<int16_t> output_weights;  // [OUTPUT_WEIGHTS]
    int32_t output_bias = 0;

    QuantisedNet();

    const int16_t *feature_row(size_t feature) const {
        return feature_weights.data() + feature * HIDDEN;
    }

    bool operator==(const QuantisedNet &) const = default;
};

// Both throw std::runtime_error with the path and the reason.
QuantisedNet load_net(const std::string &path);
void save_net(const QuantisedNet &net, const std::string &path);

std::vector<uint8_t> encode_net(const QuantisedNet &net);
QuantisedNet decode_net(const std::vector<uint8_t> &bytes, const std::string &label);

} // namespace lightless

#endif // LIGHTLESS_NET_H
