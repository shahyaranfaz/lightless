#include "net.h"

#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

using namespace lightless;

namespace {

static_assert(std::endian::native == std::endian::little, "net files are little-endian");

constexpr uint32_t MAGIC = 0x4E4E5545u;
constexpr uint32_t VERSION = 3u;

constexpr size_t HEADER_BYTES = 3 * sizeof(uint32_t);
constexpr size_t PAYLOAD_BYTES = (INPUTS * HIDDEN + HIDDEN + OUTPUT_WEIGHTS) * sizeof(int16_t) + sizeof(int32_t);
static_assert(HEADER_BYTES + PAYLOAD_BYTES == NET_FILE_BYTES);

// Calls visit(pointer, bytes) for each section in file order, so that reading and
// writing cannot disagree about the layout.
template <typename Net, typename Visit> void for_each_section(Net &net, Visit visit) {
    visit(net.feature_weights.data(), net.feature_weights.size() * sizeof(int16_t));
    visit(net.feature_bias.data(), net.feature_bias.size() * sizeof(int16_t));
    visit(net.output_weights.data(), net.output_weights.size() * sizeof(int16_t));
    visit(&net.output_bias, sizeof(net.output_bias));
}

} // namespace

namespace lightless {

QuantisedNet::QuantisedNet() : feature_weights(INPUTS * HIDDEN), feature_bias(HIDDEN), output_weights(OUTPUT_WEIGHTS) {}

std::vector<uint8_t> encode_net(const QuantisedNet &net) {
    std::vector<uint8_t> bytes(NET_FILE_BYTES);
    const uint32_t header[3] = {MAGIC, VERSION, KING_BUCKETS};
    std::memcpy(bytes.data(), header, sizeof(header));

    size_t offset = sizeof(header);
    for_each_section(net, [&](const void *data, size_t size) {
        std::memcpy(bytes.data() + offset, data, size);
        offset += size;
    });
    return bytes;
}

QuantisedNet decode_net(const std::vector<uint8_t> &bytes, const std::string &label) {
    if (bytes.size() != NET_FILE_BYTES)
        throw std::runtime_error(label + ": expected " + std::to_string(NET_FILE_BYTES) + " bytes, got " +
                                 std::to_string(bytes.size()));

    uint32_t header[3];
    std::memcpy(header, bytes.data(), sizeof(header));
    if (header[0] != MAGIC) throw std::runtime_error(label + ": not an NNUE file (bad magic)");
    if (header[1] != VERSION)
        throw std::runtime_error(label + ": unsupported version " + std::to_string(header[1]) + ", expected 3");
    if (header[2] != KING_BUCKETS)
        throw std::runtime_error(label + ": unsupported king bucket count " + std::to_string(header[2]));

    QuantisedNet net;
    size_t offset = sizeof(header);
    for_each_section(net, [&](void *data, size_t size) {
        std::memcpy(data, bytes.data() + offset, size);
        offset += size;
    });
    return net;
}

QuantisedNet load_net(const std::string &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error(path + ": cannot open");

    std::vector<uint8_t> bytes(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error(path + ": read failed");
    return decode_net(bytes, path);
}

void save_net(const QuantisedNet &net, const std::string &path) {
    const std::vector<uint8_t> bytes = encode_net(net);

    // Write beside the target and rename, so a crash never leaves half a net there.
    const std::string temporary = path + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        out.close();
        if (!out) throw std::runtime_error(temporary + ": write failed");
    }
    std::filesystem::rename(temporary, path);
}

} // namespace lightless
