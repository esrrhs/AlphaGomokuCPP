#include "algo/replay.h"

#include <algorithm>

namespace algo {

ReplayBuffer::ReplayBuffer(size_t capacity) : capacity_(std::max<size_t>(1, capacity)) {
    data_.reserve(capacity_);
}

void ReplayBuffer::add(const gomoku::Sample& sample) {
    if (data_.size() < capacity_) {
        data_.push_back(sample);
        if (data_.size() == capacity_) write_ = 0;
    } else {
        data_[write_] = sample;
        write_ = (write_ + 1) % capacity_;
    }
}

void ReplayBuffer::add(const std::vector<gomoku::Sample>& samples) {
    for (const auto& s : samples) add(s);
}

}  // namespace algo
