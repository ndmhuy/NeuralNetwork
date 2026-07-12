#include "nn/Module/Sequential.hpp"
#include "nn/Module/Linear.hpp"
#include "nn/Module/Activation.hpp"
#include "nn/Module/Module.hpp"
#include "nn/Module/SequentialBuilder.hpp"
#include "nn/Tensor/Tensor.hpp"
#include "nn/Optim/Adam.hpp"
#include "nn/Loss/MSELoss.hpp"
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
#include <csignal>
#include <atomic>
#include <thread>

std::atomic<bool> g_stopTraining{false};

void handleSigInt(int sig) {
    g_stopTraining = true;
    std::cout << "\n[Signal] Interrupt received. Gracefully stopping training after the current batch/epoch..." << std::endl;
}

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

// Print ASCII representation of a 28x28 image
void printImage(const nn::Tensor& img) {
    if (img.size() != 784) {
        std::cerr << "Invalid image size: " << img.size() << std::endl;
        return;
    }
    for (int r = 0; r < 28; ++r) {
        for (int c = 0; c < 28; ++c) {
            float val = img.flat(r * 28 + c);
            if (val > 0.7f)
                std::cout << "@@";
            else if (val > 0.4f)
                std::cout << "##";
            else if (val > 0.1f)
                std::cout << "..";
            else
                std::cout << "  ";
        }
        std::cout << std::endl;
    }
}

// DDPM Scheduler containing precomputed beta & alpha values
struct DiffusionScheduler {
    int T;
    std::vector<float> beta;
    std::vector<float> alpha;
    std::vector<float> alpha_bar;
    std::vector<float> sqrt_alpha_bar;
    std::vector<float> sqrt_one_minus_alpha_bar;
    std::vector<float> sqrt_recip_alpha;
    std::vector<float> coeff_eps;
    std::vector<float> posterior_std;

    DiffusionScheduler(int timesteps = 100, float beta_start = 1e-4f, float beta_end = 0.02f)
        : T(timesteps), beta(timesteps), alpha(timesteps), alpha_bar(timesteps),
          sqrt_alpha_bar(timesteps), sqrt_one_minus_alpha_bar(timesteps),
          sqrt_recip_alpha(timesteps), coeff_eps(timesteps), posterior_std(timesteps) {
        
        for (int t = 0; t < T; ++t) {
            beta[t] = beta_start + (beta_end - beta_start) * (static_cast<float>(t) / (T - 1));
            alpha[t] = 1.0f - beta[t];
        }
        
        alpha_bar[0] = alpha[0];
        for (int t = 1; t < T; ++t) {
            alpha_bar[t] = alpha_bar[t - 1] * alpha[t];
        }

        for (int t = 0; t < T; ++t) {
            sqrt_alpha_bar[t] = std::sqrt(alpha_bar[t]);
            sqrt_one_minus_alpha_bar[t] = std::sqrt(1.0f - alpha_bar[t]);
            sqrt_recip_alpha[t] = 1.0f / std::sqrt(alpha[t]);
            coeff_eps[t] = beta[t] / sqrt_one_minus_alpha_bar[t];

            if (t == 0) {
                posterior_std[t] = 0.0f;
            } else {
                float var = (1.0f - alpha_bar[t - 1]) / (1.0f - alpha_bar[t]) * beta[t];
                posterior_std[t] = std::sqrt(var);
            }
        }
    }
};

// Helper to compute sinusoidal time embeddings for a batch of timesteps t
nn::Tensor computeTimeEmbedding(const std::vector<int>& batch_t, int dim) {
    int B = static_cast<int>(batch_t.size());
    nn::Tensor embed({B, dim});
    float* embedData = embed.rawData();
    for (int b = 0; b < B; ++b) {
        float tVal = static_cast<float>(batch_t[b]);
        for (int i = 0; i < dim / 2; ++i) {
            float freq = std::pow(10000.0f, -2.0f * i / static_cast<float>(dim));
            embedData[b * dim + 2 * i] = std::sin(tVal * freq);
            embedData[b * dim + 2 * i + 1] = std::cos(tVal * freq);
        }
    }
    return embed;
}

// Conditional Diffusion Model (Noise Predictor)
class ConditionalDiffusionModel : public nn::Module {
public:
    ConditionalDiffusionModel(int inputDim, int timeDim, int classDim, int hiddenDim) {
        projX_ = std::make_unique<nn::Linear>(inputDim, hiddenDim);
        projT_ = std::make_unique<nn::Linear>(timeDim, hiddenDim);
        projY_ = std::make_unique<nn::Linear>(classDim, hiddenDim);

        net_ = nn::SequentialBuilder()
            .add<nn::BatchNorm>(hiddenDim)
            .add(nn::Activation::ReLU())
            .add<nn::Dropout>(0.1f)
            .add(std::make_unique<nn::ResidualBlock>(
                nn::SequentialBuilder()
                    .add<nn::Linear>(hiddenDim, hiddenDim)
                    .add<nn::BatchNorm>(hiddenDim)
                    .add(nn::Activation::ReLU())
                    .add<nn::Linear>(hiddenDim, hiddenDim)
                    .add<nn::BatchNorm>(hiddenDim)
                    .build()
            ))
            .add(nn::Activation::ReLU())
            .add(std::make_unique<nn::ResidualBlock>(
                nn::SequentialBuilder()
                    .add<nn::Linear>(hiddenDim, hiddenDim)
                    .add<nn::BatchNorm>(hiddenDim)
                    .add(nn::Activation::ReLU())
                    .add<nn::Linear>(hiddenDim, hiddenDim)
                    .add<nn::BatchNorm>(hiddenDim)
                    .build()
            ))
            .add(nn::Activation::ReLU())
            .add<nn::Linear>(hiddenDim, inputDim)
            .build();

        registerModule("projX", projX_.get());
        registerModule("projT", projT_.get());
        registerModule("projY", projY_.get());
        registerModule("net", net_.get());
    }

    nn::Tensor forward(const nn::Tensor& input) override {
        return input;
    }

    nn::Tensor predictNoise(const nn::Tensor& x_t, const nn::Tensor& t_embed, const nn::Tensor& y_label) {
        nn::Tensor h_x = projX_->forward(x_t);
        nn::Tensor h_t = projT_->forward(t_embed);
        nn::Tensor h_y = projY_->forward(y_label);
        nn::Tensor h = h_x + h_t + h_y;
        return net_->forward(h);
    }

    std::vector<nn::Tensor*> parameters() override {
        return nn::Module::parameters();
    }

    std::map<std::string, nn::Tensor*> namedParameters() override {
        return nn::Module::namedParameters();
    }

private:
    std::unique_ptr<nn::Linear> projX_;
    std::unique_ptr<nn::Linear> projT_;
    std::unique_ptr<nn::Linear> projY_;
    std::unique_ptr<nn::Sequential> net_;
};

int main() {
    // Enable Metal GPU acceleration
    nn::Device::setActive(nn::Device::metal());
    std::signal(SIGINT, handleSigInt);

    std::cout << "\n=== Part 5.6: Conditional Diffusion Model ===" << std::endl;
    auto activeDevice = nn::Device::active();
    std::cout << "Using active device: " << activeDevice->name() << std::endl;

    std::cout << "Loading MNIST dataset..." << std::endl;
    auto trainSamples = loadMNIST("data/mnist/train-images-idx3-ubyte", "data/mnist/train-labels-idx1-ubyte");
    auto testSamples = loadMNIST("data/mnist/t10k-images-idx3-ubyte", "data/mnist/t10k-labels-idx1-ubyte");

    if (trainSamples.empty() || testSamples.empty()) {
        std::cerr << "Failed to load MNIST dataset." << std::endl;
        return 1;
    }

    int batchSize = 256; // slightly smaller batch size for training speed
    nn::DataLoader trainLoader(trainSamples, batchSize);
    nn::DataLoader testLoader(testSamples, batchSize);

    std::cout << "Train set: " << trainSamples.size() << " samples" << std::endl;
    std::cout << "Test set: " << testSamples.size() << " samples" << std::endl;

    // Diffusion hyperparameters
    DiffusionScheduler scheduler(100); // T=100 for fast CPU/Metal runs
    ConditionalDiffusionModel model(784, 32, 10, 256);

    nn::Adam optimizer(0.001f);
    nn::MSELoss criterion;

    // Load checkpoint if exists
    std::ifstream checkFile("diffusion_checkpoint.bin");
    if (checkFile.good()) {
        std::cout << "Found existing checkpoint 'diffusion_checkpoint.bin'. Load weights? (y/n): ";
        std::string loadChoice;
        std::getline(std::cin, loadChoice);
        if (loadChoice == "y" || loadChoice == "Y") {
            if (nn::Checkpoint::load("diffusion_checkpoint.bin", model.parameters())) {
                std::cout << "Checkpoint loaded successfully!" << std::endl;
            } else {
                std::cout << "Failed to load checkpoint." << std::endl;
            }
        }
    }

    std::cout << "\n=== Diffusion Interactive Menu ===" << std::endl;
    std::cout << "1. Train the Diffusion Model interactively" << std::endl;
    std::cout << "2. Load checkpoint 'diffusion_checkpoint.bin'" << std::endl;
    std::cout << "3. Interactive Denoising Demo (watch a digit generate step-by-step)" << std::endl;
    std::cout << "4. Generate custom digit sequence (e.g. 2026) and save stitched PNG" << std::endl;
    std::cout << "5. Exit" << std::endl;

    std::string line;
    std::mt19937 rng(std::random_device{}());
    std::normal_distribution<float> normDist(0.0f, 1.0f);
    std::uniform_int_distribution<int> tDist(0, scheduler.T - 1);

    while (true) {
        std::cout << "\nEnter choice (1, 2, 3, 4, or 5): ";
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;

        if (line == "5" || line == "q" || line == "Q") {
            break;
        } else if (line == "1") {
            // Interactive Training Loop
            std::cout << "Enter number of epochs to train (default: 5): ";
            std::string epStr;
            std::getline(std::cin, epStr);
            int epochs = epStr.empty() ? 5 : std::stoi(epStr);

            model.train();
            g_stopTraining = false;
            std::cout << "Training Diffusion Model for " << epochs << " epochs. Press Ctrl+C to interrupt gracefully." << std::endl;

            for (int epoch = 1; epoch <= epochs; ++epoch) {
                if (g_stopTraining) break;
                trainLoader.shuffle();

                float epochLoss = 0.0f;
                int numBatches = trainLoader.numBatches();
                auto start = std::chrono::high_resolution_clock::now();

                for (int batch = 0; batch < numBatches; ++batch) {
                    if (g_stopTraining) break;
                    auto batchSamples = trainLoader.getBatch(batch);
                    int curBatchSize = static_cast<int>(batchSamples.size());

                    // Prepare batch data on the CPU
                    nn::Tensor Xt({curBatchSize, 784});
                    nn::Tensor eps({curBatchSize, 784});
                    nn::Tensor yLabels({curBatchSize, 10});
                    std::vector<int> batch_t(curBatchSize);

                    float* xtData = Xt.rawData();
                    float* epsData = eps.rawData();
                    float* yLabelData = yLabels.rawData();

                    for (int s = 0; s < curBatchSize; ++s) {
                        int t = tDist(rng);
                        batch_t[s] = t;

                        // One-hot label
                        for (int j = 0; j < 10; ++j) {
                            yLabelData[s * 10 + j] = batchSamples[s].label.flat(j);
                        }

                        // Add noise to normalized x0 in [-1, 1]
                        float sab = scheduler.sqrt_alpha_bar[t];
                        float som = scheduler.sqrt_one_minus_alpha_bar[t];
                        for (int j = 0; j < 784; ++j) {
                            float x0 = 2.0f * batchSamples[s].features.flat(j) - 1.0f;
                            float noiseVal = normDist(rng);
                            epsData[s * 784 + j] = noiseVal;
                            xtData[s * 784 + j] = sab * x0 + som * noiseVal;
                        }
                    }

                    // Compute sinusoidal time embeddings
                    nn::Tensor tEmbeds = computeTimeEmbedding(batch_t, 32);

                    // Forward pass & loss
                    optimizer.zeroGrad(model.parameters());
                    nn::Tensor predEps = model.predictNoise(Xt, tEmbeds, yLabels);
                    nn::Tensor loss = criterion(predEps, eps);
                    
                    // Backward pass & optimizer step
                    loss.backward();
                    optimizer.step(model.parameters());

                    epochLoss += loss.flat(0);
                }

                auto end = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double, std::milli> duration = end - start;

                float avgLoss = epochLoss / numBatches;
                std::cout << "  Epoch " << epoch << "/" << epochs 
                          << " | Loss: " << std::fixed << std::setprecision(5) << avgLoss 
                          << " | Time: " << std::fixed << std::setprecision(1) << (duration.count() / 1000.0) << "s" << std::endl;

                // Epoch preview: denoise a digit (e.g. target 5) and show in ASCII to trace learning!
                if (epoch % 1 == 0 || epoch == epochs) {
                    std::cout << "  Epoch Progress Denoising Preview (Target: 5)..." << std::endl;
                    nn::NoGrad guard;
                    nn::Tensor x_sample({1, 784});
                    float* sData = x_sample.rawData();
                    for (int j = 0; j < 784; ++j) sData[j] = normDist(rng);

                    for (int t = scheduler.T - 1; t >= 0; --t) {
                        nn::Tensor t_emb = computeTimeEmbedding({t}, 32);
                        nn::Tensor y_emb({1, 10});
                        y_emb.fill(0.0f);
                        y_emb({0, 5}) = 1.0f; // Target 5

                        nn::Tensor pred = model.predictNoise(x_sample, t_emb, y_emb);
                        float cx = scheduler.sqrt_recip_alpha[t];
                        float ce = scheduler.coeff_eps[t];
                        float std_t = scheduler.posterior_std[t];

                        for (int j = 0; j < 784; ++j) {
                            float z = (t > 0) ? normDist(rng) : 0.0f;
                            sData[j] = cx * (sData[j] - ce * pred.rawData()[j]) + std_t * z;
                        }
                    }

                    // Convert and print image
                    nn::Tensor finalSample({1, 784});
                    for (int j = 0; j < 784; ++j) {
                        finalSample.flat(j) = std::max(0.0f, std::min(1.0f, (sData[j] + 1.0f) / 2.0f));
                    }
                    printImage(finalSample);
                }
            }

            // Save checkpoint
            std::cout << "\nSaving checkpoint to 'diffusion_checkpoint.bin'..." << std::endl;
            if (nn::Checkpoint::save("diffusion_checkpoint.bin", model.parameters())) {
                std::cout << "Checkpoint saved successfully." << std::endl;
            } else {
                std::cerr << "Warning: Failed to save checkpoint." << std::endl;
            }
            model.eval();

        } else if (line == "2") {
            if (nn::Checkpoint::load("diffusion_checkpoint.bin", model.parameters())) {
                std::cout << "Checkpoint loaded successfully!" << std::endl;
            } else {
                std::cout << "Failed to load checkpoint. Make sure 'diffusion_checkpoint.bin' exists." << std::endl;
            }
            model.eval();

        } else if (line == "3") {
            std::cout << "Enter target digit to generate (0-9): ";
            std::string digitStr;
            std::getline(std::cin, digitStr);
            if (digitStr.empty() || digitStr[0] < '0' || digitStr[0] > '9') {
                std::cout << "Invalid digit!" << std::endl;
                continue;
            }
            int targetDigit = digitStr[0] - '0';

            std::cout << "\nStarting Denoising Reverse Process for digit " << targetDigit << "..." << std::endl;
            nn::NoGrad guard;
            model.eval();

            nn::Tensor x({1, 784});
            float* xData = x.rawData();
            for (int j = 0; j < 784; ++j) {
                xData[j] = normDist(rng);
            }

            // Denoising loop
            for (int t = scheduler.T - 1; t >= 0; --t) {
                nn::Tensor t_emb = computeTimeEmbedding({t}, 32);
                nn::Tensor y_emb({1, 10});
                y_emb.fill(0.0f);
                y_emb({0, targetDigit}) = 1.0f;

                nn::Tensor pred = model.predictNoise(x, t_emb, y_emb);
                float cx = scheduler.sqrt_recip_alpha[t];
                float ce = scheduler.coeff_eps[t];
                float std_t = scheduler.posterior_std[t];

                for (int j = 0; j < 784; ++j) {
                    float z = (t > 0) ? normDist(rng) : 0.0f;
                    xData[j] = cx * (xData[j] - ce * pred.rawData()[j]) + std_t * z;
                }

                // Debug stats
                if (t == scheduler.T - 1 || t == 80 || t == 60 || t == 40 || t == 20 || t == 0) {
                    float min_x = xData[0], max_x = xData[0], sum_x = 0.0f;
                    float min_p = pred.rawData()[0], max_p = pred.rawData()[0], sum_p = 0.0f;
                    for (int j = 0; j < 784; ++j) {
                        min_x = std::min(min_x, xData[j]);
                        max_x = std::max(max_x, xData[j]);
                        sum_x += xData[j];
                        min_p = std::min(min_p, pred.rawData()[j]);
                        max_p = std::max(max_p, pred.rawData()[j]);
                        sum_p += pred.rawData()[j];
                    }
                    std::cout << "  [Debug t=" << t << "] x min/max/mean: " << min_x << "/" << max_x << "/" << (sum_x/784.0f)
                              << " | pred min/max/mean: " << min_p << "/" << max_p << "/" << (sum_p/784.0f) << std::endl;
                }

                // Show step visual progress
                if (t == scheduler.T - 1 || t == 80 || t == 60 || t == 40 || t == 20 || t == 0) {
                    std::cout << "\n[Timestep t = " << t << "]" << std::endl;
                    nn::Tensor finalSample({1, 784});
                    for (int j = 0; j < 784; ++j) {
                        finalSample.flat(j) = std::max(0.0f, std::min(1.0f, (xData[j] + 1.0f) / 2.0f));
                    }
                    printImage(finalSample);
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
            }

        } else if (line == "4") {
            std::cout << "Enter a sequence of digits to generate (e.g. 2026): ";
            std::string seq;
            if (!std::getline(std::cin, seq)) continue;
            std::vector<int> targets;
            bool valid = true;
            for (char c : seq) {
                if (c >= '0' && c <= '9') {
                    targets.push_back(c - '0');
                } else {
                    std::cout << "Error: Only digits 0-9 are allowed." << std::endl;
                    valid = false;
                    break;
                }
            }
            if (!valid || targets.empty()) continue;

            std::cout << "Generating sequence..." << std::endl;
            std::vector<std::vector<float>> generatedImages;
            generatedImages.reserve(targets.size());

            nn::NoGrad guard;
            model.eval();

            for (size_t i = 0; i < targets.size(); ++i) {
                int targetDigit = targets[i];
                std::cout << "  Generating digit " << targetDigit << "... " << std::flush;

                nn::Tensor x({1, 784});
                float* xData = x.rawData();
                for (int j = 0; j < 784; ++j) {
                    xData[j] = normDist(rng);
                }

                for (int t = scheduler.T - 1; t >= 0; --t) {
                    nn::Tensor t_emb = computeTimeEmbedding({t}, 32);
                    nn::Tensor y_emb({1, 10});
                    y_emb.fill(0.0f);
                    y_emb({0, targetDigit}) = 1.0f;

                    nn::Tensor pred = model.predictNoise(x, t_emb, y_emb);
                    float cx = scheduler.sqrt_recip_alpha[t];
                    float ce = scheduler.coeff_eps[t];
                    float std_t = scheduler.posterior_std[t];

                    for (int j = 0; j < 784; ++j) {
                        float z = (t > 0) ? normDist(rng) : 0.0f;
                        xData[j] = cx * (xData[j] - ce * pred.rawData()[j]) + std_t * z;
                    }
                }

                // Collect final image data mapped to [0,1]
                std::vector<float> imgData(784);
                for (int j = 0; j < 784; ++j) {
                    imgData[j] = std::max(0.0f, std::min(1.0f, (xData[j] + 1.0f) / 2.0f));
                }
                generatedImages.push_back(imgData);
                std::cout << "Done." << std::endl;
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
            std::string pyCmd = "./venv/bin/python scripts/save_image.py build/generated_sequence.bin generated_sequence.png";
            int ret = std::system(pyCmd.c_str());
            if (ret == 0) {
                std::cout << "Stitched image saved successfully! Path: generated_sequence.png" << std::endl;
                
                // Print ASCII representation of the stitched image sequence
                std::cout << "\nStitched Digit Sequence (ASCII Preview):" << std::endl;
                for (int r = 0; r < 28; ++r) {
                    for (const auto& img : generatedImages) {
                        for (int c = 0; c < 28; ++c) {
                            float val = img[r * 28 + c];
                            if (val > 0.5f) std::cout << "@@";
                            else if (val > 0.2f) std::cout << "##";
                            else if (val > 0.05f) std::cout << "..";
                            else std::cout << "  ";
                        }
                        std::cout << "  "; // spacer
                    }
                    std::cout << std::endl;
                }
            } else {
                std::cerr << "Error: Stitched image generation failed." << std::endl;
            }
        } else {
            std::cout << "Invalid choice. Please choose 1, 2, 3, 4, or 5." << std::endl;
        }
    }

    std::cout << "Exiting. Goodbye!" << std::endl;
    return 0;
}
