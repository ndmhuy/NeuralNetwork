#pragma once

#include "nn/Data/DataSample.hpp"
#include <vector>

namespace nn {

class DataLoader {
public:
    DataLoader(const std::vector<DataSample>& samples, int batchSize);

    // TODO: Implement shuffle functionality
    void shuffle();

    // TODO: Implement batch iterator or simple getter
    // For now, simple getter to support standard loop
    std::vector<DataSample> getBatch(int batchIndex) const;
    int numBatches() const;

private:
    std::vector<DataSample> samples_;
    int batchSize_;
};

} // namespace nn
