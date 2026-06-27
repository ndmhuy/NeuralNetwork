#pragma once

#include "nn/Data/DataSample.hpp"
#include <vector>
#include <random>
#include <algorithm>

namespace nn {

// DataLoader provides shuffling and batched access to a dataset.
// In the C# Perceptron project, DatasetLoader combined data generation with
// iteration. Here we separate concerns: DataSample holds data, DataLoader
// handles shuffling and batching.
//
// Phase 3 (Task 3.18) will add a proper Iterator interface for range-based for.

class DataLoader {
public:
    DataLoader(const std::vector<DataSample>& samples, int batchSize);

    // Shuffle the dataset (Fisher-Yates via std::shuffle)
    void shuffle();

    // Get a batch of samples by batch index
    // Returns samples[batchIndex * batchSize_ .. (batchIndex+1) * batchSize_)
    std::vector<DataSample> getBatch(int batchIndex) const;

    // Number of complete batches (drops incomplete last batch)
    int numBatches() const;

    // Total number of samples
    int numSamples() const;

    // Direct access to individual sample (for single-sample training like C# Program.cs)
    const DataSample& operator[](int index) const;

private:
    std::vector<DataSample> samples_;
    int batchSize_;
    std::mt19937 rng_;
};

} // namespace nn
