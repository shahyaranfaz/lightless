#include "integer_eval.h"
#include "net.h"
#include "position.h"

#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lightless;

namespace {

constexpr const char *USAGE = "usage: lightless eval <net.nnue> <positions.fen>\n"
                              "  Prints the raw output, the engine score and the FEN of each line.\n";

int eval(const std::string &net_path, const std::string &fen_path) {
    const QuantisedNet net = load_net(net_path);
    std::ifstream fens(fen_path);
    if (!fens) throw std::runtime_error(fen_path + ": cannot open");
    for (std::string fen; std::getline(fens, fen);) {
        if (fen.empty()) continue;
        const int32_t raw = raw_output(net, make_sample(parse_fen(fen)));
        std::cout << raw << '\t' << engine_score(raw) << '\t' << fen << '\n';
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        if (args.size() == 3 && args[0] == "eval") return eval(args[1], args[2]);
        std::cerr << USAGE;
        return 2;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
