#include "nn/Module/Sequential.hpp"
#include "nn/Module/Linear.hpp"
#include "nn/Module/Activation.hpp"
#include "nn/Module/Module.hpp"
#include "nn/Module/SequentialBuilder.hpp"
#include "nn/Tensor/Tensor.hpp"
#include "nn/Optim/Adam.hpp"
#include "nn/Loss/MSELoss.hpp"
#include "nn/Loss/CrossEntropyLoss.hpp"
#include "nn/Module/ResidualBlock.hpp"
#include "nn/Module/BatchNorm.hpp"
#include "nn/Module/Dropout.hpp"
#include "nn/Data/DataLoader.hpp"
#include "nn/Autograd/NoGrad.hpp"
#include "nn/Core/Device.hpp"
#include "nn/Training/Checkpoint.hpp"

#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <tuple>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <algorithm>
#include <chrono>

// Helper functions for loading MNIST
static uint32_t swapEndian(uint32_t val) {
    return ((val << 24) & 0xff000000) | ((val << 8) & 0x00ff0000) | ((val >> 8) & 0x0000ff00) |
           ((val >> 24) & 0x000000ff);
}

static std::vector<nn::DataSample> loadMNIST(const std::string& imagePath, const std::string& labelPath) {
    std::ifstream imgFile(imagePath, std::ios::binary);
    std::ifstream lblFile(labelPath, std::ios::binary);

    if (!imgFile.is_open() || !lblFile.is_open()) {
        std::cerr << "Failed to open MNIST files! Make sure they exist in data/mnist/" << std::endl;
        return {};
    }

    uint32_t magicImg = 0, numImages = 0, numRows = 0, numCols = 0;
    imgFile.read(reinterpret_cast<char*>(&magicImg), 4);
    imgFile.read(reinterpret_cast<char*>(&numImages), 4);
    imgFile.read(reinterpret_cast<char*>(&numRows), 4);
    imgFile.read(reinterpret_cast<char*>(&numCols), 4);
    numImages = swapEndian(numImages);
    numRows = swapEndian(numRows);
    numCols = swapEndian(numCols);

    uint32_t magicLbl = 0, numLabels = 0;
    lblFile.read(reinterpret_cast<char*>(&magicLbl), 4);
    lblFile.read(reinterpret_cast<char*>(&numLabels), 4);
    numLabels = swapEndian(numLabels);

    if (numImages != numLabels) {
        std::cerr << "Image and label counts do not match!" << std::endl;
        return {};
    }

    std::vector<nn::DataSample> dataset;
    dataset.reserve(numImages);

    int imageSize = numRows * numCols;
    std::vector<uint8_t> imgBuf(imageSize);
    uint8_t lbl;

    for (uint32_t i = 0; i < numImages; ++i) {
        imgFile.read(reinterpret_cast<char*>(imgBuf.data()), imageSize);
        lblFile.read(reinterpret_cast<char*>(&lbl), 1);

        nn::Tensor features({1, imageSize});
        for (int j = 0; j < imageSize; ++j) {
            features({0, j}) = imgBuf[j] / 255.0f;
        }

        nn::Tensor label({1, 10});
        label.fill(0.0f);
        if (lbl < 10) label({0, lbl}) = 1.0f;

        dataset.emplace_back(features, label);
    }

    return dataset;
}

namespace nn {

// Custom KLD autograd node
class KLDBackward : public GradFn {
public:
    KLDBackward(Tensor mu, Tensor logVar, float beta)
        : mu_(std::move(mu)), logVar_(std::move(logVar)), beta_(beta) {}

    std::string name() const override { return "KLDBackward"; }

    std::vector<Tensor> backward(const Tensor& gradOutput) override {
        float go = gradOutput.flat(0);
        int B = mu_.shape()[0];
        int N = mu_.size();

        Tensor gradMu(mu_.shape());
        Tensor gradLogVar(logVar_.shape());

        const float* muData = mu_.rawData();
        const float* lvData = logVar_.rawData();
        float* gMuData = gradMu.rawData();
        float* gLvData = gradLogVar.rawData();

        float factorMu = go * beta_ / static_cast<float>(B);
        float factorLv = go * beta_ / (2.0f * static_cast<float>(B));

        for (int i = 0; i < N; ++i) {
            gMuData[i] = muData[i] * factorMu;
            gLvData[i] = (std::exp(lvData[i]) - 1.0f) * factorLv;
        }

        return {gradMu, gradLogVar};
    }

    std::vector<Tensor> inputs() const override {
        return {mu_, logVar_};
    }

private:
    Tensor mu_;
    Tensor logVar_;
    float beta_;
};

Tensor computeKLDLoss(const Tensor& mu, const Tensor& logVar, float beta) {
    int B = mu.shape()[0];
    int N = mu.size();

    Tensor lossVal({1});
    float sumKLD = 0.0f;
    const float* muData = mu.rawData();
    const float* lvData = logVar.rawData();

    for (int i = 0; i < N; ++i) {
        float m = muData[i];
        float lv = lvData[i];
        sumKLD += -0.5f * (1.0f + lv - m * m - std::exp(lv));
    }

    lossVal.flat(0) = beta * sumKLD / static_cast<float>(B);

    if (GradMode::is_enabled() && (mu.requiresGrad() || logVar.requiresGrad())) {
        lossVal.setRequiresGrad(true);
        lossVal.setGradFn(std::make_shared<KLDBackward>(mu, logVar, beta));
    }

    return lossVal;
}

} // namespace nn

// Shallower VAE
class VAE : public nn::Module {
public:
    VAE(int inputDim, int latentDim) : latentDim_(latentDim) {
        encoderCommon_ = nn::SequentialBuilder()
            .add<nn::Linear>(inputDim, 128)
            .add<nn::BatchNorm>(128)
            .add(nn::Activation::ReLU())
            .add<nn::Dropout>(0.2f)
            // Block 1 (128 -> 128)
            .add(std::make_unique<nn::ResidualBlock>(
                nn::SequentialBuilder()
                    .add<nn::Linear>(128, 128)
                    .add<nn::BatchNorm>(128)
                    .add(nn::Activation::ReLU())
                    .add<nn::Dropout>(0.2f)
                    .add<nn::Linear>(128, 128)
                    .add<nn::BatchNorm>(128)
                    .build()
            ))
            .add(nn::Activation::ReLU())
            .build();

        fcMu_ = std::make_unique<nn::Linear>(128, latentDim);
        fcLogVar_ = std::make_unique<nn::Linear>(128, latentDim);

        decoder_ = nn::SequentialBuilder()
            .add<nn::Linear>(latentDim, 128)
            .add<nn::BatchNorm>(128)
            .add(nn::Activation::ReLU())
            // Block 1 (128 -> 128)
            .add(std::make_unique<nn::ResidualBlock>(
                nn::SequentialBuilder()
                    .add<nn::Linear>(128, 128)
                    .add<nn::BatchNorm>(128)
                    .add(nn::Activation::ReLU())
                    .add<nn::Linear>(128, 128)
                    .add<nn::BatchNorm>(128)
                    .build()
            ))
            .add(nn::Activation::ReLU())
            .add<nn::Linear>(128, inputDim)
            .add(nn::Activation::Sigmoid())
            .build();

        registerModule("encoderCommon", encoderCommon_.get());
        registerModule("fcMu", fcMu_.get());
        registerModule("fcLogVar", fcLogVar_.get());
        registerModule("decoder", decoder_.get());
    }

    std::tuple<nn::Tensor, nn::Tensor, nn::Tensor> forwardVAE(const nn::Tensor& input) {
        nn::Tensor h = encoderCommon_->forward(input);
        nn::Tensor mu = fcMu_->forward(h);
        nn::Tensor logVar = fcLogVar_->forward(h);

        nn::Tensor z;
        if (isTraining()) {
            nn::Tensor eps(mu.shape());
            static thread_local std::mt19937 rng{std::random_device{}()};
            std::normal_distribution<float> dist(0.0f, 1.0f);
            float* epsData = eps.rawData();
            for (int i = 0; i < eps.size(); ++i) {
                epsData[i] = dist(rng);
            }
            z = nn::Tensor(mu.shape());
            z = mu + exp(logVar * 0.5f) * eps;
        } else {
            z = mu;
        }

        nn::Tensor recon = decoder_->forward(z);
        return {recon, mu, logVar};
    }

    nn::Tensor forward(const nn::Tensor& input) override {
        auto [recon, mu, logVar] = forwardVAE(input);
        return recon;
    }

    nn::Tensor decode(const nn::Tensor& z) {
        return decoder_->forward(z);
    }

private:
    std::unique_ptr<nn::Sequential> encoderCommon_;
    std::unique_ptr<nn::Linear> fcMu_;
    std::unique_ptr<nn::Linear> fcLogVar_;
    std::unique_ptr<nn::Sequential> decoder_;
    int latentDim_;
};

// MNIST MLP Classifier
class MNISTClassifier : public nn::Module {
public:
    MNISTClassifier(int inputDim, int numClasses) {
        net_ = nn::SequentialBuilder()
            .add<nn::Linear>(inputDim, 128)
            .add<nn::BatchNorm>(128)
            .add(nn::Activation::ReLU())
            .add<nn::Dropout>(0.2f)
            .add<nn::Linear>(128, numClasses)
            .add(nn::Activation::Softmax())
            .build();
        registerModule("net", net_.get());
    }

    nn::Tensor forward(const nn::Tensor& input) override {
        return net_->forward(input);
    }

private:
    std::unique_ptr<nn::Sequential> net_;
};

int main() {
    nn::Device::setActive(nn::Device::metal());
    std::cout << "\n=== Part 5.6: VAE Generation Guided by Classifier ===" << std::endl;
    std::cout << "Using active device: " << nn::Device::active()->name() << std::endl;

    std::cout << "Loading MNIST dataset..." << std::endl;
    auto trainSamples = loadMNIST("data/mnist/train-images-idx3-ubyte", "data/mnist/train-labels-idx1-ubyte");
    auto testSamples = loadMNIST("data/mnist/t10k-images-idx3-ubyte", "data/mnist/t10k-labels-idx1-ubyte");

    if (trainSamples.empty() || testSamples.empty()) {
        std::cerr << "Failed to load MNIST dataset." << std::endl;
        return 1;
    }

    int batchSize = 512;
    nn::DataLoader trainLoader(trainSamples, batchSize);
    nn::DataLoader testLoader(testSamples, batchSize);

    // Initialize models
    int latentDim = 16;
    VAE vaeModel(784, latentDim);
    MNISTClassifier classifier(784, 10);

    // --- 1. Load or Train VAE ---
    std::ifstream vaeCheck("vae_checkpoint.bin");
    bool vaeLoaded = false;
    if (vaeCheck.good()) {
        std::cout << "Loading VAE weights from 'vae_checkpoint.bin'..." << std::endl;
        vaeLoaded = nn::Checkpoint::load("vae_checkpoint.bin", vaeModel.parameters());
    }
    
    if (!vaeLoaded) {
        std::cout << "Training VAE model from scratch (5 epochs)..." << std::endl;
        nn::Adam vaeOpt(0.005f);
        nn::MSELoss criterion;
        float beta = 0.001f;

        for (int epoch = 1; epoch <= 5; ++epoch) {
            trainLoader.shuffle();
            float epochLoss = 0.0f;
            int numBatches = trainLoader.numBatches();

            for (int batch = 0; batch < numBatches; ++batch) {
                auto batchSamples = trainLoader.getBatch(batch);
                int curBatchSize = static_cast<int>(batchSamples.size());

                nn::Tensor X({curBatchSize, 784});
                float* xData = X.rawData();
                for (int s = 0; s < curBatchSize; ++s) {
                    for (int j = 0; j < 784; ++j) {
                        xData[s * 784 + j] = batchSamples[s].features.flat(j);
                    }
                }

                vaeOpt.zeroGrad(vaeModel.parameters());
                auto [recon, mu, logVar] = vaeModel.forwardVAE(X);
                nn::Tensor rLoss = criterion(recon, X);
                nn::Tensor kLoss = nn::computeKLDLoss(mu, logVar, beta);
                nn::Tensor tLoss = rLoss + kLoss;
                tLoss.backward();
                vaeOpt.step(vaeModel.parameters());
                epochLoss += tLoss.flat(0);
            }
            std::cout << "  Epoch " << epoch << " | VAE Train Loss: " << (epochLoss / numBatches) << std::endl;
        }
        nn::Checkpoint::save("vae_checkpoint.bin", vaeModel.parameters());
    }

    // --- 2. Load or Train Classifier ---
    std::ifstream classCheck("classifier_checkpoint.bin");
    bool classifierLoaded = false;
    if (classCheck.good()) {
        std::cout << "Loading Classifier weights from 'classifier_checkpoint.bin'..." << std::endl;
        classifierLoaded = nn::Checkpoint::load("classifier_checkpoint.bin", classifier.parameters());
    }

    if (!classifierLoaded) {
        std::cout << "Training MNIST Classifier from scratch (5 epochs)..." << std::endl;
        nn::Adam classOpt(0.005f);
        nn::CrossEntropyLoss criterion;

        for (int epoch = 1; epoch <= 5; ++epoch) {
            trainLoader.shuffle();
            float epochLoss = 0.0f;
            int numBatches = trainLoader.numBatches();

            for (int batch = 0; batch < numBatches; ++batch) {
                auto batchSamples = trainLoader.getBatch(batch);
                int curBatchSize = static_cast<int>(batchSamples.size());

                nn::Tensor X({curBatchSize, 784});
                nn::Tensor Y({curBatchSize, 10});
                float* xData = X.rawData();
                float* yData = Y.rawData();
                for (int s = 0; s < curBatchSize; ++s) {
                    for (int j = 0; j < 784; ++j) {
                        xData[s * 784 + j] = batchSamples[s].features.flat(j);
                    }
                    for (int j = 0; j < 10; ++j) {
                        yData[s * 10 + j] = batchSamples[s].label.flat(j);
                    }
                }

                classOpt.zeroGrad(classifier.parameters());
                nn::Tensor out = classifier.forward(X);
                nn::Tensor loss = criterion(out, Y);
                loss.backward();
                classOpt.step(classifier.parameters());
                epochLoss += loss.flat(0);
            }
            std::cout << "  Epoch " << epoch << " | Classifier Train Loss: " << (epochLoss / numBatches) << std::endl;
        }
        nn::Checkpoint::save("classifier_checkpoint.bin", classifier.parameters());
    }

    // Set models to evaluation mode
    vaeModel.eval();
    classifier.eval();

    // --- 3. Interactive Digit Generation Loop ---
    std::cout << "\nMNIST VAE-Classifier digit generator ready!" << std::endl;
    std::string inputStr;
    std::mt19937 rng(std::random_device{}());
    std::normal_distribution<float> normDist(0.0f, 1.0f);

    while (true) {
        std::cout << "\nEnter a sequence of digits to generate (e.g. 2026, or 'q' to quit): ";
        if (!std::getline(std::cin, inputStr)) break;
        if (inputStr.empty()) continue;
        if (inputStr == "q" || inputStr == "Q") break;

        std::vector<int> targets;
        bool valid = true;
        for (char c : inputStr) {
            if (c >= '0' && c <= '9') {
                targets.push_back(c - '0');
            } else {
                std::cout << "Error: Only digits 0-9 are allowed." << std::endl;
                valid = false;
                break;
            }
        }
        if (!valid) continue;

        std::cout << "Generating sequence..." << std::endl;
        std::vector<std::vector<float>> generatedImages;
        generatedImages.reserve(targets.size());

        for (size_t i = 0; i < targets.size(); ++i) {
            int targetDigit = targets[i];
            std::cout << "  Searching for digit " << targetDigit << "... " << std::flush;

            int attempts = 0;
            const int maxAttempts = 1000;
            bool found = false;

            while (attempts < maxAttempts) {
                attempts++;

                // 1. Sample z ~ N(0, I)
                nn::Tensor z({1, latentDim});
                for (int d = 0; d < latentDim; ++d) {
                    z.flat(d) = normDist(rng);
                }

                // 2. Decode z using VAE
                nn::Tensor recon;
                {
                    nn::NoGrad guard;
                    recon = vaeModel.decode(z);
                }

                // 3. Classify the reconstructed image
                nn::Tensor logits;
                {
                    nn::NoGrad guard;
                    logits = classifier.forward(recon);
                }

                // 4. Get index of maximum probability
                int predClass = 0;
                float maxProb = logits.flat(0);
                for (int c = 1; c < 10; ++c) {
                    if (logits.flat(c) > maxProb) {
                        maxProb = logits.flat(c);
                        predClass = c;
                    }
                }

                // 5. Match target
                if (predClass == targetDigit && maxProb >= 0.70f) {
                    std::cout << "Found in " << attempts << " attempts (Confidence: " 
                              << std::fixed << std::setprecision(1) << (maxProb * 100.0f) << "%)" << std::endl;
                    
                    std::vector<float> imgData(784);
                    std::copy(recon.rawData(), recon.rawData() + 784, imgData.begin());
                    generatedImages.push_back(imgData);
                    found = true;
                    break;
                }
            }

            if (!found) {
                std::cout << "Failed to find after " << maxAttempts << " attempts." << std::endl;
            }
        }

        if (generatedImages.size() != targets.size()) {
            std::cout << "Generation incomplete, skipping image saving." << std::endl;
            continue;
        }

        // Write to binary file
        std::string filename = "build/generated_sequence.bin";
        std::ofstream outBin(filename, std::ios::binary);
        if (!outBin.is_open()) {
            std::cerr << "Failed to open output file " << filename << std::endl;
            continue;
        }

        uint32_t numImages = static_cast<uint32_t>(generatedImages.size());
        outBin.write(reinterpret_cast<const char*>(&numImages), 4);
        for (const auto& img : generatedImages) {
            outBin.write(reinterpret_cast<const char*>(img.data()), 784 * sizeof(float));
        }
        outBin.close();

        // Run python stitching helper
        std::cout << "Saving image as PNG..." << std::endl;
        std::string pyCmd = "python3 scripts/save_image.py build/generated_sequence.bin generated_sequence.png";
        int ret = std::system(pyCmd.c_str());
        if (ret == 0) {
            std::cout << "Stitched image saved successfully! Path: generated_sequence.png" << std::endl;
        } else {
            std::cerr << "Error: Stitched image generation failed." << std::endl;
        }
    }

    return 0;
}
