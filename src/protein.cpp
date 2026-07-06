#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <iomanip>
#include <csignal>
#include "nn/Tensor/Tensor.hpp"
#include "nn/Data/DataSample.hpp"
#include "nn/Data/DataLoader.hpp"
#include "nn/Module/Sequential.hpp"
#include "nn/Module/Linear.hpp"
#include "nn/Module/BatchNorm.hpp"
#include "nn/Module/Activation.hpp"
#include "nn/Module/Dropout.hpp"
#include "nn/Optim/SGD.hpp"
#include "nn/Loss/MSELoss.hpp"
#include "nn/Core/Device.hpp"
#include "nn/Autograd/NoGrad.hpp"

// Global flag for cooperative stop via Ctrl+C
volatile std::sig_atomic_t g_stopTraining = 0;
void handleSigInt(int sig) {
    g_stopTraining = 1;
}

// Pre-Activation Residual Block with Batch Normalization
class ResidualBlock : public nn::Module {
public:
    ResidualBlock(int inputDim, int outputDim)
        : inputDim_(inputDim), outputDim_(outputDim) {
        
        bn1_ = std::make_unique<nn::BatchNorm>(inputDim);
        act1_ = nn::Activation::ReLU();
        linear1_ = std::make_unique<nn::Linear>(inputDim, outputDim);
        
        bn2_ = std::make_unique<nn::BatchNorm>(outputDim);
        act2_ = nn::Activation::ReLU();
        linear2_ = std::make_unique<nn::Linear>(outputDim, outputDim);
        
        registerModule("bn1", bn1_.get());
        registerModule("act1", act1_.get());
        registerModule("linear1", linear1_.get());
        
        registerModule("bn2", bn2_.get());
        registerModule("act2", act2_.get());
        registerModule("linear2", linear2_.get());
        
        if (inputDim != outputDim) {
            projection_ = std::make_unique<nn::Linear>(inputDim, outputDim);
            registerModule("projection", projection_.get());
        }
    }
    
    nn::Tensor forward(const nn::Tensor& input) override {
        // Pre-Activation path: BN -> ReLU -> Linear
        nn::Tensor out = bn1_->forward(input);
        out = act1_->forward(out);
        out = linear1_->forward(out);
        
        out = bn2_->forward(out);
        out = act2_->forward(out);
        out = linear2_->forward(out);
        
        nn::Tensor residual = input;
        if (projection_) {
            residual = projection_->forward(input);
        }
        
        return out + residual;
    }
    
private:
    int inputDim_;
    int outputDim_;
    std::unique_ptr<nn::BatchNorm> bn1_;
    std::unique_ptr<nn::Activation> act1_;
    std::unique_ptr<nn::Linear> linear1_;
    std::unique_ptr<nn::BatchNorm> bn2_;
    std::unique_ptr<nn::Activation> act2_;
    std::unique_ptr<nn::Linear> linear2_;
    std::unique_ptr<nn::Linear> projection_{nullptr};
};

// CSV parsing utility
std::vector<nn::DataSample> loadCASPCSV(const std::string& filepath) {
    std::vector<nn::DataSample> samples;
    std::ifstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open CASP file: " << filepath << std::endl;
        return samples;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string val;
        std::vector<float> row;
        try {
            while (std::getline(ss, val, ',')) {
                row.push_back(std::stof(val));
            }
        } catch (const std::exception& e) {
            continue; // Skip header / corrupted lines
        }

        if (row.size() < 10) {
            continue; // needs 9 features + 1 target
        }

        std::vector<float> features(row.begin(), row.begin() + 9);
        float label = row[9];

        samples.emplace_back(
            nn::Tensor(features, {1, 9}),
            nn::Tensor({label}, {1, 1})
        );
    }
    return samples;
}

int main() {
    nn::Device::setActive(nn::Device::cpu());
    std::cout << "========================================================================\n";
    std::cout << "=== CASP Demo: Protein Tertiary Structure RMSD Regression Forecasting ===\n";
    std::cout << "========================================================================\n\n";

    // Load CSV splits
    std::vector<nn::DataSample> trainSamples = loadCASPCSV("data/protein_train.csv");
    std::vector<nn::DataSample> testSamples = loadCASPCSV("data/protein_test.csv");

    if (trainSamples.empty() || testSamples.empty()) {
        std::cerr << "Failed to load protein datasets. Run 'python3 scripts/prepare_protein_data.py' first." << std::endl;
        return 1;
    }

    std::cout << "Loaded " << trainSamples.size() << " training protein structures." << std::endl;
    std::cout << "Loaded " << testSamples.size() << " testing protein structures (unseen validation universe)." << std::endl;
    std::cout << std::endl;

    nn::DataLoader trainLoader(trainSamples, 256); // Mini-batch size of 256

    // ── Build Deep ResNet Model ──
    nn::Sequential model;
    model.add(std::make_unique<nn::Linear>(9, 128));
    model.add(std::make_unique<ResidualBlock>(128, 128));
    model.add(std::make_unique<ResidualBlock>(128, 128));
    model.add(std::make_unique<ResidualBlock>(128, 128));
    model.add(std::make_unique<ResidualBlock>(128, 128));
    model.add(std::make_unique<nn::BatchNorm>(128));
    model.add(nn::Activation::ReLU());
    model.add(std::make_unique<nn::Dropout>(0.10f)); // Normalization + mild regularization
    model.add(std::make_unique<nn::Linear>(128, 1));

    auto params = model.parameters();
    int totalParams = 0;
    for (nn::Tensor* p : params) totalParams += p->size();
    std::cout << "ResNet Architecture: Linear(9,128) -> 4x PreActResidualBlock(128,128) -> BatchNorm -> ReLU -> Dropout(0.10) -> Linear(128,1)\n";
    std::cout << "Total trainable parameters: " << totalParams << std::endl;
    std::cout << std::endl;

    // ── Setup Training Loop ──
    nn::SGD optimizer(0.001f); // Pre-Activation and BatchNorm allows stable larger updates
    nn::MSELoss criterion;
    const int maxEpochs = 40;
    float prevLoss = 1e30f;

    std::signal(SIGINT, handleSigInt);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Training ResNet on biophysical features... (Press Ctrl+C to stop early and evaluate)\n\n";

    for (int epoch = 1; epoch <= maxEpochs; ++epoch) {
        if (g_stopTraining) {
            std::cout << "  (Training interrupted by user at epoch " << epoch << ")\n";
            break;
        }

        trainLoader.shuffle();
        float epochLoss = 0.0f;
        int batchesProcessed = 0;

        for (int batch = 0; batch < trainLoader.numBatches(); ++batch) {
            if (g_stopTraining) break;

            auto batchSamples = trainLoader.getBatch(batch);
            int batchSize = static_cast<int>(batchSamples.size());

            nn::Tensor X({batchSize, 9});
            nn::Tensor Y({batchSize, 1});

            for (int s = 0; s < batchSize; ++s) {
                for (int j = 0; j < 9; ++j) {
                    X({s, j}) = batchSamples[s].features.flat(j);
                }
                Y({s, 0}) = batchSamples[s].label.flat(0);
            }

            nn::Tensor yHat = model.forward(X);
            nn::Tensor loss = criterion(yHat, Y);
            epochLoss += loss.flat(0);

            loss.backward();
            optimizer.step(params);
            optimizer.zeroGrad(params);
            batchesProcessed++;
        }

        if (batchesProcessed > 0) {
            epochLoss /= batchesProcessed;
        }

        std::cout << "  Epoch " << std::setw(2) << epoch << " | Train MSE Loss: " << std::setw(8) << epochLoss << std::endl;

        if (epoch > 5 && std::abs(prevLoss - epochLoss) < 0.0001f) {
            std::cout << "  (Early stopping - loss plateau at epoch " << epoch << ")\n";
            break;
        }
        prevLoss = epochLoss;
    }

    std::cout << "\nEvaluating on test set (unseen protein structures)...\n";
    model.eval(); // Switch to evaluation mode: locks BatchNorm and disables Dropout

    float testMSE = 0.0f;
    std::vector<float> trueYVals;
    std::vector<float> predYVals;
    float sumTrueY = 0.0f;

    std::cout << "\n--- Sample Protein Predictions (First 15 Structures of Test Set) ---\n";
    std::cout << std::setw(12) << "True RMSD" << std::setw(15) << "Pred RMSD" << std::setw(12) << "Error" << std::endl;
    std::cout << std::string(42, '-') << std::endl;

    for (size_t i = 0; i < testSamples.size(); ++i) {
        const auto& sample = testSamples[i];
        
        nn::Tensor pred = model.forward(sample.features);
        float predY = pred.flat(0);
        float trueY = sample.label.flat(0);
        float error = predY - trueY;

        testMSE += error * error;

        trueYVals.push_back(trueY);
        predYVals.push_back(predY);
        sumTrueY += trueY;

        if (i < 15) {
            std::cout << std::setw(12) << trueY << std::setw(15) << predY << std::setw(12) << error << std::endl;
        }
    }
    testMSE /= static_cast<float>(testSamples.size());
    std::cout << std::string(42, '-') << std::endl;

    // R^2 calculation
    float meanTrueY = sumTrueY / static_cast<float>(testSamples.size());
    float tss = 0.0f;
    float rss = 0.0f;
    for (size_t i = 0; i < testSamples.size(); ++i) {
        float diff = trueYVals[i] - meanTrueY;
        tss += diff * diff;
        float err = predYVals[i] - trueYVals[i];
        rss += err * err;
    }
    float r2 = 1.0f - (rss / (tss + 1e-8f));
    float r_val = (r2 >= 0.0f) ? std::sqrt(r2) : 0.0f;

    std::cout << "\n=== Final Protein Predictive Performance ===\n";
    std::cout << "Test MSE (RMSD):            " << testMSE << std::endl;
    std::cout << "Test R^2 (Explained Var):     " << r2 << std::endl;
    std::cout << "Test R (Correlation):         " << r_val << std::endl;
    std::cout << "==========================================\n";

    return 0;
}
