#pragma once

#include <cstdint>
#include <string>

#include "torch_nn/model.h"

namespace torch_nn {

struct CheckpointMeta {
    int64_t update = 0;
    ModelConfig config;
    int sims = 0;
    uint64_t seed = 0;
};

// Writes <dir>/model.pt and <dir>/meta.txt (creating <dir> if needed).
void saveCheckpoint(const GomokuNet& net, const std::string& dir, int64_t update, int sims,
                    uint64_t seed);

// Reads <dir>/meta.txt into meta. Returns false if the file is missing.
bool readMeta(const std::string& dir, CheckpointMeta& meta);

// Loads <dir>/model.pt into an already constructed network. Returns false on
// failure.
bool loadCheckpoint(GomokuNet& net, const std::string& dir);

}  // namespace torch_nn
