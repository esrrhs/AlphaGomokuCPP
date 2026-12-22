#pragma once

#include <cstddef>
#include <vector>

#include "gomoku/features.h"

namespace algo {

// Fixed-capacity ring buffer of self-play positions.
class ReplayBuffer {
public:
    explicit ReplayBuffer(size_t capacity = 100000);

    void add(const gomoku::Sample& sample);
    void add(const std::vector<gomoku::Sample>& samples);

    size_t size() const { return data_.size(); }
    size_t capacity() const { return capacity_; }
    bool empty() const { return data_.empty(); }

    const gomoku::Sample& sampleAt(size_t i) const {
        if (data_.size() < capacity_) return data_[i];
        return data_[(write_ + i) % capacity_];
    }

    void clear() {
        data_.clear();
        write_ = 0;
    }

private:
    std::vector<gomoku::Sample> data_;
    size_t capacity_;
    size_t write_ = 0;  // next overwrite position once full (oldest sample)
};

}  // namespace algo
