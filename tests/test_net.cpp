#include "check.h"
#include "integer_eval.h"
#include "net.h"
#include "params.h"

#include <cmath>
#include <filesystem>
#include <random>

using namespace lightless;

namespace {

QuantisedNet random_net() {
    std::mt19937 rng(7);
    const auto fill = [&](std::vector<int16_t> &values) {
        for (int16_t &value : values)
            value = static_cast<int16_t>(static_cast<int>(rng() % 601) - 300);
    };
    QuantisedNet net;
    fill(net.feature_weights);
    fill(net.feature_bias);
    fill(net.output_weights);
    net.output_bias = -123'456;
    return net;
}

void file_round_trip() {
    const QuantisedNet net = random_net();
    CHECK(decode_net(encode_net(net), "memory") == net, "encode then decode changed the net");

    const std::string path = (std::filesystem::temp_directory_path() / "lightless_test_net.nnue").string();
    save_net(net, path);
    CHECK(std::filesystem::file_size(path) == NET_FILE_BYTES, "wrong file size");
    CHECK(load_net(path) == net, "save then load changed the net");
    std::filesystem::remove(path);
}

void bad_files_are_rejected() {
    const std::vector<uint8_t> good = encode_net(QuantisedNet());
    const auto corrupt = [&](size_t offset, uint8_t value) {
        std::vector<uint8_t> bytes = good;
        bytes[offset] = value;
        return bytes;
    };
    std::vector<uint8_t> longer = good;
    longer.push_back(0);

    CHECK_THROWS(decode_net({}, "empty"));
    CHECK_THROWS(decode_net(longer, "trailing byte"));
    CHECK_THROWS(decode_net(corrupt(0, 0), "magic"));
    CHECK_THROWS(decode_net(corrupt(4, 4), "version"));
    CHECK_THROWS(decode_net(corrupt(8, 8), "king buckets"));
    CHECK_THROWS(load_net("does/not/exist.nnue"));
}

void quantising_undoes_loading() {
    const QuantisedNet net = random_net();
    CHECK(quantise(Params<float>(net)) == net, "float");
    CHECK(quantise(Params<double>(net)) == net, "double");
}

void quantising_rounds_half_to_even_and_checks_range() {
    Params<double> params;
    params.feature_bias()[0] = 2.5 / UNIT;
    params.feature_bias()[1] = 3.5 / UNIT;
    params.feature_bias()[2] = -2.5 / UNIT;
    // The real and factoriser weights are summed before rounding: 0.3 + 0.3 is 1.
    params.weight()[0] = 0.3 / UNIT;
    params.factoriser()[0] = 0.3 / UNIT;

    const QuantisedNet net = quantise(params);
    CHECK(net.feature_bias[0] == 2 && net.feature_bias[1] == 4 && net.feature_bias[2] == -2, "rounding");
    CHECK(net.feature_row(0)[0] == 1, "factoriser must be added before rounding");
    CHECK(net.feature_row(PLANES)[0] == 0, "0.3 alone rounds to 0");

    params.output_weights()[0] = 200.0; // 51,000 steps does not fit int16
    CHECK_THROWS(quantise(params));
}

void clipping_limits_the_combined_weight() {
    Params<double> params;
    params.factoriser()[0] = 0.5;
    params.weight()[0] = 0.7;                       // 1.2 combined, too large
    params.weight()[size_t{PLANES} * HIDDEN] = 0.2; // the same feature in the next bucket, fine
    clip_feature_weights(params);
    CHECK(std::abs(params.weight()[0] - 0.49) < 1e-15, params.weight()[0]);
    CHECK(params.weight()[size_t{PLANES} * HIDDEN] == 0.2, "in range, must not move");
    CHECK(params.factoriser()[0] == 0.5, "the factoriser itself is never clipped");
}

void malformed_fens_are_rejected() {
    CHECK_THROWS(parse_fen(""));
    CHECK_THROWS(parse_fen("8/8/8/8/8/8/8/8 w - - 0 1"));
    CHECK_THROWS(parse_fen("4k3/8/8/8/8/8/8/4K3"));
    CHECK_THROWS(parse_fen("4k3/8/8/8/8/8/4K3 w - - 0 1"));
    CHECK_THROWS(parse_fen("4k3/9/8/8/8/8/8/4K3 w - - 0 1"));
    CHECK_THROWS(parse_fen("4k3/8/8/8/8/8/8/4KX2 w - - 0 1"));
}

// Swapping the colours and flipping the board must not change the evaluation.
void evaluation_is_colour_symmetric() {
    const QuantisedNet net = random_net();
    for (const Position &position : load_test_positions()) {
        Position mirrored = position;
        for (size_t i = 0; i < position.piece_count; ++i) {
            Piece &piece = mirrored.pieces[i];
            piece.square ^= 56;
            piece.colour ^= 1;
        }
        mirrored.king_square = {position.king_square[1] ^ 56, position.king_square[0] ^ 56};
        mirrored.side_to_move ^= 1;
        CHECK(raw_output(net, make_sample(position)) == raw_output(net, make_sample(mirrored)), "not symmetric");
    }
}

void real_net_survives_every_path(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> original((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto same_bytes = [&](const QuantisedNet &net) {
        const std::vector<uint8_t> bytes = encode_net(net);
        return std::equal(bytes.begin(), bytes.end(), original.begin(), original.end(),
                          [](uint8_t a, char b) { return a == static_cast<uint8_t>(b); });
    };

    const QuantisedNet net = load_net(path);
    CHECK(same_bytes(net), "load then save");
    CHECK(same_bytes(quantise(Params<float>(net))), "load, convert to float, export");
}

} // namespace

int main(int argc, char **argv) {
    file_round_trip();
    bad_files_are_rejected();
    quantising_undoes_loading();
    quantising_rounds_half_to_even_and_checks_range();
    clipping_limits_the_combined_weight();
    malformed_fens_are_rejected();
    evaluation_is_colour_symmetric();

    const std::string net_path = argc > 1 ? argv[1] : "";
    if (net_path.empty())
        std::cout << "no net given, so the real net was not checked\n";
    else
        real_net_survives_every_path(net_path);
    return check::result();
}
