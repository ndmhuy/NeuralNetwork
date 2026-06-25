#include "nn/Data/DataLoader.hpp"

namespace nn {

DataLoader::DataLoader(const std::vector<DataSample>& samples, int batchSize)
    : samples_(samples), batchSize_(batchSize) {}

void DataLoader::shuffle() {
    // TODO: Implement shuffle
}

std::vector<DataSample> DataLoader::getBatch(int batchIndex) const {
    // TODO: Implement batch slicing
    return {};
}

int DataLoader::numBatches() const {
    // TODO: Implement batch count calculation
    return 0;
}

} // namespace nn
