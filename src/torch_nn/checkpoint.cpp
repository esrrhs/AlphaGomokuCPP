#include "torch_nn/checkpoint.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_map>

namespace torch_nn {

void saveCheckpoint(const GomokuNet& net, const std::string& dir, int64_t update, int sims,
                    uint64_t seed) {
    std::filesystem::create_directories(dir);
    net->save(dir + "/model.pt");
    std::ofstream f(dir + "/meta.txt");
    f << "update=" << update << "\n";
    f << "channels=" << net->config.channels << "\n";
    f << "blocks=" << net->config.blocks << "\n";
    f << "value_hidden=" << net->config.valueHidden << "\n";
    f << "sims=" << sims << "\n";
    f << "seed=" << seed << "\n";
}

bool readMeta(const std::string& dir, CheckpointMeta& meta) {
    std::ifstream f(dir + "/meta.txt");
    if (!f) return false;
    std::unordered_map<std::string, std::string> kv;
    std::string line;
    while (std::getline(f, line)) {
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
    auto getInt = [&](const std::string& key, int64_t def) -> int64_t {
        auto it = kv.find(key);
        if (it == kv.end()) return def;
        try {
            return std::stoll(it->second);
        } catch (...) {
            return def;
        }
    };
    meta.update = getInt("update", 0);
    meta.config.channels = getInt("channels", 64);
    meta.config.blocks = getInt("blocks", 4);
    meta.config.valueHidden = getInt("value_hidden", 128);
    meta.sims = static_cast<int>(getInt("sims", 0));
    meta.seed = static_cast<uint64_t>(getInt("seed", 0));
    return true;
}

bool loadCheckpoint(GomokuNet& net, const std::string& dir) {
    try {
        net->load(dir + "/model.pt");
    } catch (const std::exception& e) {
        std::cerr << "failed to load " << dir << "/model.pt: " << e.what() << std::endl;
        return false;
    }
    return true;
}

}  // namespace torch_nn
