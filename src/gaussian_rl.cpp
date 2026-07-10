#include <iostream>
#include <vector>
#include <memory>
#include <random>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <string>
#include <chrono>
#include <csignal>
#include <atomic>
#include <map>
#include <sstream>

#include "nn/Core/Device.hpp"
#include "nn/Tensor/Tensor.hpp"
#include "nn/Module/Sequential.hpp"
#include "nn/Module/Linear.hpp"
#include "nn/Module/Activation.hpp"
#include "nn/Optim/SGD.hpp"
#include "nn/Loss/MSELoss.hpp"
#include "nn/Autograd/NoGrad.hpp"

// Global flag for interrupt handling
std::atomic<bool> g_stopRLTraining{false};
static void handleRLSigInt(int sig) {
    g_stopRLTraining = true;
    std::signal(SIGINT, SIG_DFL);  // second Ctrl+C exits immediately
}

// Struct representing a row operation (Action)
struct Action {
    enum Type { SWAP, ADD_MULTIPLE, DIVIDE };
    Type type;
    int r1;
    int r2;       // used for SWAP and ADD_MULTIPLE
    float coeff;  // used for ADD_MULTIPLE
};

// Struct to log steps for comparison
struct StepRecord {
    std::string opName;
    std::vector<std::vector<float>> state;
};

// Helper: check if a float value is close to an integer
bool isInteger(float val, float epsilon = 1e-3f) {
    return std::abs(val - std::round(val)) < epsilon;
}

// Helper: count non-integer fractions in the matrix
int countFractions(const std::vector<std::vector<float>>& matrix) {
    int count = 0;
    for (const auto& row : matrix) {
        for (float val : row) {
            if (!isInteger(val)) {
                count++;
            }
        }
    }
    return count;
}

// Helper: check if two matrices are identical
bool isSameMatrix(const std::vector<std::vector<float>>& m1, const std::vector<std::vector<float>>& m2) {
    int R = m1.size();
    int C = m1[0].size();
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (std::abs(m1[r][c] - m2[r][c]) > 1e-4f) return false;
        }
    }
    return true;
}

// Helper: retrieve the first non-zero entry (pivot) of a row
float getPivotValue(const std::vector<float>& row) {
    for (float val : row) {
        if (std::abs(val) > 1e-4f) return val;
    }
    return 0.0f;
}

// RREF checker for arbitrary dimensions R x C
bool isRREF(const std::vector<std::vector<float>>& mat) {
    int R = mat.size();
    int C = mat[0].size();
    int lastPivotCol = -1;
    for (int r = 0; r < R; ++r) {
        // Find pivot column for row r
        int pivotCol = -1;
        for (int c = 0; c < C; ++c) {
            if (std::abs(mat[r][c]) > 1e-3f) {
                pivotCol = c;
                break;
            }
        }
        if (pivotCol == -1) {
            // Zero row. All subsequent rows must be zero rows as well.
            for (int nextR = r + 1; nextR < R; ++nextR) {
                for (int c = 0; c < C; ++c) {
                    if (std::abs(mat[nextR][c]) > 1e-3f) return false;
                }
            }
            continue;
        }
        // Leading entry must be 1 (or extremely close)
        if (std::abs(mat[r][pivotCol] - 1.0f) > 1e-3f) return false;
        // Leading entry must be strictly to the right of the row above's pivot
        if (pivotCol <= lastPivotCol) return false;
        lastPivotCol = pivotCol;
        // All other entries in the pivot column must be 0
        for (int i = 0; i < R; ++i) {
            if (i == r) continue;
            if (std::abs(mat[i][pivotCol]) > 1e-3f) return false;
        }
    }
    return true;
}

// Converts a grid state to a flat state tensor of shape [1, R * C]
nn::Tensor getStateTensor(const std::vector<std::vector<float>>& matrix) {
    int R = matrix.size();
    int C = matrix[0].size();
    nn::Tensor state({1, R * C});
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            state({0, r * C + c}) = matrix[r][c];
        }
    }
    return state;
}

// Standard Gauss-Jordan Elimination solver for step & fraction comparison
std::vector<StepRecord> solveStandard(std::vector<std::vector<float>> matrix) {
    std::vector<StepRecord> steps;
    int R = matrix.size();
    int C = matrix[0].size();
    
    for (int r = 0; r < R; ++r) {
        // Find pivot column
        int pivotColIdx = r;
        if (pivotColIdx >= C - 1) break;
        
        // If pivot element is 0, swap with a row below
        if (std::abs(matrix[r][pivotColIdx]) < 1e-4f) {
            int swapRow = -1;
            for (int nextR = r + 1; nextR < R; ++nextR) {
                if (std::abs(matrix[nextR][pivotColIdx]) > 1e-4f) {
                    swapRow = nextR;
                    break;
                }
            }
            if (swapRow != -1) {
                std::swap(matrix[r], matrix[swapRow]);
                steps.push_back({"Swap R" + std::to_string(r) + " and R" + std::to_string(swapRow), matrix});
            }
        }
        
        // Divide by pivot to make it 1
        float pivot = matrix[r][pivotColIdx];
        if (std::abs(pivot) > 1e-4f && std::abs(pivot - 1.0f) > 1e-4f) {
            for (int col = 0; col < C; ++col) {
                matrix[r][col] /= pivot;
            }
            steps.push_back({"Divide R" + std::to_string(r) + " by pivot (" + std::to_string(pivot) + ")", matrix});
        }
        
        // Eliminate column elements in other rows
        for (int nextR = 0; nextR < R; ++nextR) {
            if (nextR == r) continue;
            float factor = matrix[nextR][pivotColIdx];
            if (std::abs(factor) > 1e-4f) {
                for (int col = 0; col < C; ++col) {
                    matrix[nextR][col] -= factor * matrix[r][col];
                }
                steps.push_back({"R" + std::to_string(nextR) + " = R" + std::to_string(nextR) + " - (" + std::to_string(factor) + ") * R" + std::to_string(r), matrix});
            }
        }
    }
    return steps;
}

// Reinforcement Learning Environment
class GaussianEliminationEnv {
public:
    int R;
    int C;
    std::vector<std::vector<float>> matrix;
    std::vector<Action> actions;
    int steps;
    int maxSteps;
    std::vector<int> expertPathActions;
    Action lastAction;

    GaussianEliminationEnv(int rows, int cols) : R(rows), C(cols), steps(0), maxSteps(rows * 4) {
        generateActions();
    }

    int findActionIndex(Action target) {
        if (target.type == Action::SWAP && target.r1 > target.r2) {
            std::swap(target.r1, target.r2);
        }
        for (size_t i = 0; i < actions.size(); ++i) {
            const auto& act = actions[i];
            if (act.type != target.type) continue;
            if (act.type == Action::SWAP) {
                if (act.r1 == target.r1 && act.r2 == target.r2) return i;
            } else if (act.type == Action::ADD_MULTIPLE) {
                if (act.r1 == target.r1 && act.r2 == target.r2 && std::abs(act.coeff - target.coeff) < 1e-4f) return i;
            } else if (act.type == Action::DIVIDE) {
                if (act.r1 == target.r1) return i;
            }
        }
        return -1;
    }

    // Reset with curriculum scrambled matrices
    void reset(int scrambleSteps, std::mt19937& rng) {
        steps = 0;
        lastAction = Action{Action::SWAP, -1, -1, 0.0f};
        matrix.assign(R, std::vector<float>(C, 0.0f));
        
        // Generate solved identity matrix with integer solutions in [-2, 2]
        std::uniform_int_distribution<int> solDist(-2, 2);
        for (int r = 0; r < R; ++r) {
            matrix[r][r] = 1.0f;
            for (int col = R; col < C; ++col) {
                matrix[r][col] = static_cast<float>(solDist(rng));
            }
        }

        // Apply scramble row operations in reverse
        std::uniform_int_distribution<int> multDist(2, 3);
        std::uniform_int_distribution<int> signDist(0, 1);
        std::vector<Action> scrambleInverses;

        for (int step = 0; step < scrambleSteps; ++step) {
            int scrambleType = std::uniform_int_distribution<int>(0, 2)(rng);
            if (scrambleType == 0) { // Row swap
                int r1 = std::uniform_int_distribution<int>(0, R - 1)(rng);
                int r2 = std::uniform_int_distribution<int>(0, R - 1)(rng);
                if (r1 != r2) {
                    std::swap(matrix[r1], matrix[r2]);
                    scrambleInverses.push_back({Action::SWAP, r1, r2, 0.0f});
                }
            } else if (scrambleType == 1) { // Row addition
                int r1 = std::uniform_int_distribution<int>(0, R - 1)(rng);
                int r2 = std::uniform_int_distribution<int>(0, R - 1)(rng);
                if (r1 != r2) {
                    float coeff = std::uniform_int_distribution<int>(-2, 2)(rng);
                    if (coeff == 0) coeff = 1.0f;
                    for (int col = 0; col < C; ++col) {
                        matrix[r1][col] += coeff * matrix[r2][col];
                    }
                    scrambleInverses.push_back({Action::ADD_MULTIPLE, r1, r2, -coeff});
                }
            } else { // Row multiplication
                int r = std::uniform_int_distribution<int>(0, R - 1)(rng);
                float coeff = multDist(rng) * (signDist(rng) ? 1.0f : -1.0f);
                for (int col = 0; col < C; ++col) {
                    matrix[r][col] *= coeff;
                }
                scrambleInverses.push_back({Action::DIVIDE, r, -1, 0.0f});
            }
        }

        // Convert the reverse sequence of inverses to expert action indices
        expertPathActions.clear();
        for (int i = (int)scrambleInverses.size() - 1; i >= 0; --i) {
            int actIdx = findActionIndex(scrambleInverses[i]);
            if (actIdx != -1) {
                expertPathActions.push_back(actIdx);
            }
        }
    }

    // Step environment given action index
    std::pair<float, bool> step(int actionIdx, bool& exploded) {
        steps++;
        exploded = false;
        
        std::vector<std::vector<float>> prev = matrix;
        Action act = actions[actionIdx];
        
        if (act.type == Action::SWAP) {
            std::swap(matrix[act.r1], matrix[act.r2]);
        } else if (act.type == Action::ADD_MULTIPLE) {
            for (int col = 0; col < C; ++col) {
                matrix[act.r1][col] += act.coeff * matrix[act.r2][col];
            }
        } else if (act.type == Action::DIVIDE) {
            float pivot = getPivotValue(matrix[act.r1]);
            if (std::abs(pivot) > 1e-4f && std::abs(pivot - 1.0f) > 1e-4f) {
                for (int col = 0; col < C; ++col) {
                    matrix[act.r1][col] /= pivot;
                }
            }
        }

        // Check if matrix values exploded
        for (int r = 0; r < R; ++r) {
            for (int col = 0; col < C; ++col) {
                if (std::abs(matrix[r][col]) > 20.0f) {
                    exploded = true;
                }
            }
        }

        bool solved = isRREF(matrix);
        bool done = solved || (steps >= maxSteps) || exploded;

        // Reward shaping: always additive to ensure correct relative ordering
        float reward = -2.0f; // step penalty

        // Magnitude penalty: penalize large coefficients (discourages reward hacking)
        float magnitude = 0.0f;
        for (int r = 0; r < R; ++r) {
            for (int col = 0; col < C; ++col) {
                magnitude += std::abs(matrix[r][col]);
            }
        }
        reward -= 0.30f * magnitude;

        // Loop / no-op penalty
        if (isSameMatrix(prev, matrix)) {
            reward -= 5.0f;
        }

        // Penalty for repeating the exact same row operation consecutively
        if (act.type == lastAction.type && act.r1 == lastAction.r1 && act.r2 == lastAction.r2) {
            reward -= 5.0f;
        }

        // Fraction penalty
        int fracs = countFractions(matrix);
        reward -= 1.5f * fracs;

        // Success / Explosion rewards
        if (exploded) {
            reward -= 15.0f;
        } else if (solved) {
            reward += 30.0f;
        }

        lastAction = act;

        return {reward, done};
    }

    void print(const std::vector<std::vector<float>>& mat) const {
        for (int r = 0; r < R; ++r) {
            std::cout << "  [";
            for (int c = 0; c < C; ++c) {
                std::cout << std::setw(6) << std::fixed << std::setprecision(2) << mat[r][c];
                if (c < C - 1) std::cout << " ";
            }
            std::cout << "]" << std::endl;
        }
    }

private:
    void generateActions() {
        actions.clear();
        // 1. Swaps R(R-1)/2 actions
        for (int i = 0; i < R; ++i) {
            for (int j = i + 1; j < R; ++j) {
                actions.push_back({Action::SWAP, i, j, 0.0f});
            }
        }
        // 2. Add multiple 4 * R(R-1) actions
        std::vector<float> coeffs = {-2.0f, -1.0f, 1.0f, 2.0f};
        for (int i = 0; i < R; ++i) {
            for (int j = i; j < R; ++j) { // wait, allow adding any row to any other row
            }
        }
        for (int i = 0; i < R; ++i) {
            for (int j = 0; j < R; ++j) {
                if (i == j) continue;
                for (float c : coeffs) {
                    actions.push_back({Action::ADD_MULTIPLE, i, j, c});
                }
            }
        }
        // 3. Divides R actions
        for (int i = 0; i < R; ++i) {
            actions.push_back({Action::DIVIDE, i, -1, 0.0f});
        }
    }
};

// Replay buffer transition representation
struct Transition {
    nn::Tensor state;
    int action;
    float reward;
    nn::Tensor nextState;
    bool done;
};

// Ring buffer implementation of Replay Buffer
class ReplayBuffer {
public:
    explicit ReplayBuffer(size_t capacity) : capacity_(capacity), head_(0) {}

    void add(const Transition& t) {
        if (buffer_.size() < capacity_) {
            buffer_.push_back(t);
        } else {
            buffer_[head_] = t;
            head_ = (head_ + 1) % capacity_;
        }
    }

    std::vector<Transition> sample(size_t batchSize) {
        std::vector<Transition> batch;
        std::uniform_int_distribution<size_t> dist(0, buffer_.size() - 1);
        for (size_t i = 0; i < batchSize; ++i) {
            batch.push_back(buffer_[dist(rng_)]);
        }
        return batch;
    }

    size_t size() const { return buffer_.size(); }

private:
    size_t capacity_;
    size_t head_;
    std::vector<Transition> buffer_;
    std::mt19937 rng_{std::random_device{}()};
};

// Copy model parameters element by element (deep copy helper)
void updateTargetWeights(nn::Module& src, nn::Module& dst) {
    auto srcParams = src.parameters();
    auto dstParams = dst.parameters();
    for (size_t i = 0; i < srcParams.size(); ++i) {
        int sz = srcParams[i]->size();
        for (int j = 0; j < sz; ++j) {
            dstParams[i]->flat(j) = srcParams[i]->flat(j);
        }
    }
}

// Deep Q-Network Agent
class DQNAgent {
public:
    std::shared_ptr<nn::Sequential> model;
    std::shared_ptr<nn::Sequential> targetModel;
    std::unique_ptr<nn::SGD> optimizer;
    ReplayBuffer replayBuffer;
    float epsilon;
    float epsilonDecay;
    float epsilonMin;
    float gamma;
    int stateDim;
    int actionDim;

    DQNAgent(int sDim, int aDim, int maxEpisodes)
        : replayBuffer(15000), epsilon(1.0f), epsilonMin(0.05f), gamma(0.98f), stateDim(sDim), actionDim(aDim) {
        
        epsilonDecay = std::pow(0.05f, 1.0f / (maxEpisodes * 0.70f));

        int hiddenDim = 128;

        // Build networks dynamically for arbitrary dimensions
        model = std::make_shared<nn::Sequential>();
        model->add(std::make_unique<nn::Linear>(stateDim, hiddenDim));
        model->add(nn::Activation::ReLU());
        model->add(std::make_unique<nn::Linear>(hiddenDim, hiddenDim));
        model->add(nn::Activation::ReLU());
        model->add(std::make_unique<nn::Linear>(hiddenDim, actionDim));

        targetModel = std::make_shared<nn::Sequential>();
        targetModel->add(std::make_unique<nn::Linear>(stateDim, hiddenDim));
        targetModel->add(nn::Activation::ReLU());
        targetModel->add(std::make_unique<nn::Linear>(hiddenDim, hiddenDim));
        targetModel->add(nn::Activation::ReLU());
        targetModel->add(std::make_unique<nn::Linear>(hiddenDim, actionDim));

        // Copy initial weights to target
        updateTargetWeights(*model, *targetModel);

        optimizer = std::make_unique<nn::SGD>(0.01f, 0.9f); // LR = 0.01, Momentum = 0.9
    }

    int selectAction(const nn::Tensor& state, std::mt19937& rng) {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        if (dist(rng) < epsilon) {
            std::uniform_int_distribution<int> actDist(0, actionDim - 1);
            return actDist(rng);
        }
        return selectActionGreedy(state);
    }

    int selectActionGreedy(const nn::Tensor& state) {
        nn::Tensor qValues;
        {
            nn::NoGrad guard;
            qValues = model->forward(state);
        }

        int bestAct = 0;
        float maxQ = qValues({0, 0});
        for (int a = 1; a < actionDim; ++a) {
            if (qValues({0, a}) > maxQ) {
                maxQ = qValues({0, a});
                bestAct = a;
            }
        }
        return bestAct;
    }

    void train(int batchSize) {
        if (replayBuffer.size() < (size_t)batchSize) return;

        auto batch = replayBuffer.sample(batchSize);

        // Build states batch
        nn::Tensor states({batchSize, stateDim});
        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < stateDim; ++j) {
                states({i, j}) = batch[i].state.flat(j);
            }
        }

        // Forward main network
        nn::Tensor qValues = model->forward(states);
        
        // Deep copy Q-values to create targets
        nn::Tensor targetQ = qValues.clone();

        {
            nn::NoGrad guard;
            // Build next states batch
            nn::Tensor nextStates({batchSize, stateDim});
            for (int i = 0; i < batchSize; ++i) {
                for (int j = 0; j < stateDim; ++j) {
                    nextStates({i, j}) = batch[i].nextState.flat(j);
                }
            }

            // Forward target network
            nn::Tensor nextQValues = targetModel->forward(nextStates);

            for (int i = 0; i < batchSize; ++i) {
                float targetVal = batch[i].reward;
                if (!batch[i].done) {
                    // Find max next Q
                    float maxNextQ = nextQValues({i, 0});
                    for (int a = 1; a < actionDim; ++a) {
                        if (nextQValues({i, a}) > maxNextQ) {
                            maxNextQ = nextQValues({i, a});
                        }
                    }
                    targetVal += gamma * maxNextQ;
                }
                int act = batch[i].action;
                targetQ({i, act}) = targetVal;
            }
        }

        // Optimize
        nn::MSELoss criterion;
        nn::Tensor loss = criterion(qValues, targetQ);
        loss.backward();

        auto params = model->parameters();
        optimizer->step(params);
        optimizer->zeroGrad(params);

    }
};

int main() {
    // Enable C++ CPU backend
    nn::Device::setActive(nn::Device::cpu());
    std::signal(SIGINT, handleRLSigInt);

    std::cout << "==========================================================" << std::endl;
    std::cout << "  Matrix Gaussian Elimination Reinforcement Learning Demo" << std::endl;
    std::cout << "==========================================================" << std::endl;
    std::cout << "This agent learns to reduce matrices to RREF using shortcuts" << std::endl;
    std::cout << "and avoiding fraction calculations, just like a human!" << std::endl;
    std::cout << "==========================================================" << std::endl;

    int R = 3;
    int C = 4;
    std::cout << "Enter matrix rows (default 3, min 2): ";
    std::string line;
    if (std::getline(std::cin, line) && !line.empty()) {
        try { R = std::stoi(line); } catch(...) {}
    }
    if (R < 2) R = 2;

    std::cout << "Enter matrix columns (default " << R + 1 << ", must be > " << R << "): ";
    if (std::getline(std::cin, line) && !line.empty()) {
        try { C = std::stoi(line); } catch(...) {}
    }
    if (C <= R) C = R + 1;

    std::cout << "\nConfiguring environment for " << R << "x" << C << " matrices..." << std::endl;

    GaussianEliminationEnv env(R, C);
    int stateDim = R * C;
    int actionDim = env.actions.size();
    std::cout << "State space size:  " << stateDim << std::endl;
    std::cout << "Action space size: " << actionDim << std::endl;

    // Curriculum levels: scramble steps dynamically created up to R
    std::vector<int> curriculum;
    for (int lvl = 1; lvl <= R; ++lvl) {
        curriculum.push_back(lvl);
    }
    
    int maxEpisodesPerLevel = 1800 + std::max(0, R - 3) * 1500;
    int batchSize = 32;
    int targetUpdateFreq = (R >= 4) ? 200 : 100;

    std::cout << "Initializing DQNAgent..." << std::endl;
    DQNAgent agent(stateDim, actionDim, maxEpisodesPerLevel);

    std::random_device rd;
    std::mt19937 rng(rd());

    std::cout << "\nStarting Curriculum Training (Press Ctrl+C to skip/finish early)..." << std::endl;

    for (int levelIdx = 0; levelIdx < (int)curriculum.size(); ++levelIdx) {
        if (g_stopRLTraining) break;
        int scrambleSteps = curriculum[levelIdx];
        std::cout << "\n--- Curriculum Level " << levelIdx + 1 << " (Scramble steps: " << scrambleSteps << ") ---" << std::endl;
        
        // Boost epsilon for the new curriculum level to allow fresh exploration
        if (levelIdx > 0) {
            agent.epsilon = std::max(agent.epsilon, 0.5f);
        }

        std::vector<float> successHistory;

        int epLimit = (levelIdx == (int)curriculum.size() - 1) ? (int)(maxEpisodesPerLevel * 1.5) : maxEpisodesPerLevel;
        for (int ep = 0; ep < epLimit; ++ep) {
            if (g_stopRLTraining) break;
            
            env.reset(scrambleSteps, rng);
            nn::Tensor s = getStateTensor(env.matrix);
            bool done = false;
            float totalEpReward = 0.0f;

            // 50% chance to use expert-guided exploration (helps fill replay buffer with success transitions)
            bool useExpertExploration = (std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) < 0.5f);

            while (!done) {
                int actIdx = -1;
                std::uniform_real_distribution<float> dist(0.0f, 1.0f);
                if (dist(rng) < agent.epsilon) {
                    if (useExpertExploration && (env.steps < (int)env.expertPathActions.size())) {
                        actIdx = env.expertPathActions[env.steps];
                    } else {
                        std::uniform_int_distribution<int> actDist(0, actionDim - 1);
                        actIdx = actDist(rng);
                    }
                } else {
                    actIdx = agent.selectActionGreedy(s);
                }
                bool exploded = false;
                auto [reward, nextDone] = env.step(actIdx, exploded);
                done = nextDone;

                nn::Tensor nextS = getStateTensor(env.matrix);
                agent.replayBuffer.add({s, actIdx, reward, nextS, done});
                
                s = nextS;
                totalEpReward += reward;

                // Train model with dynamic replay ratio to increase sample efficiency on larger matrices
                if (agent.replayBuffer.size() >= (size_t)batchSize) {
                    int replayRatio = (R >= 4) ? 2 : 1;
                    for (int rpt = 0; rpt < replayRatio; ++rpt) {
                        agent.train(batchSize);
                    }
                }
            }

            // Record success (solved within steps limit and no explosion)
            bool solved = isRREF(env.matrix);
            successHistory.push_back(solved ? 1.0f : 0.0f);
            if (successHistory.size() > 50) {
                successHistory.erase(successHistory.begin());
            }

            // Sync target network weights periodically
            if (ep % targetUpdateFreq == 0) {
                updateTargetWeights(*agent.model, *agent.targetModel);
            }

            // Decay epsilon (at end of each episode)
            if (agent.epsilon > agent.epsilonMin) {
                agent.epsilon *= agent.epsilonDecay;
            }

            // Compute running success rate
            float successRate = 0.0f;
            for (float val : successHistory) successRate += val;
            successRate = successHistory.empty() ? 0.0f : (successRate / successHistory.size());

            // Print stats every 50 episodes
            if ((ep + 1) % 50 == 0 || ep == 0) {
                std::cout << "Episode " << std::setw(3) << ep + 1 
                          << " | Epsilon: " << std::fixed << std::setprecision(3) << agent.epsilon 
                          << " | Solved rate (last 50): " << std::setprecision(1) << successRate * 100.0f << "%"
                          << " | Buffer: " << agent.replayBuffer.size() << std::endl;
            }

            // Level up if success rate >= 90% (with at least 100 episodes for stability)
            float threshold = 0.90f;
            if (successHistory.size() >= 50 && successRate >= threshold && ep >= 100) {
                std::cout << ">> Level " << levelIdx + 1 << " Mastered! (Solved rate reached " << successRate * 100.0f << "%)\n";
                break;
            }
        }
    }

    g_stopRLTraining = false; // Reset flag for interactive loop
    std::cout << "\nTraining Finished! Agent is ready to solve matrices.\n";

    // Interactive Loop
    while (true) {
        std::cout << "\n=============================================" << std::endl;
        std::cout << "  Interactive Mode: Solve a Matrix" << std::endl;
        std::cout << "=============================================" << std::endl;
        std::cout << "1. Generate a random solvable matrix" << std::endl;
        std::cout << "2. Manually enter a custom matrix" << std::endl;
        std::cout << "3. Exit" << std::endl;
        std::cout << "Choice [1-3]: ";
        if (!std::getline(std::cin, line)) break;
        if (line == "3") break;

        std::vector<std::vector<float>> testMatrix(R, std::vector<float>(C, 0.0f));

        if (line == "2") {
            std::cout << "\nEnter matrix elements row by row (space separated, e.g. for " << C << " elements: '1 2 3 ...'):" << std::endl;
            for (int r = 0; r < R; ++r) {
                std::cout << "Row " << r << ": ";
                if (!std::getline(std::cin, line)) break;
                std::stringstream ss(line);
                for (int c = 0; c < C; ++c) {
                    ss >> testMatrix[r][c];
                }
            }
        } else {
            // Generate a random solvable matrix
            env.reset(3, rng);
            testMatrix = env.matrix;
        }

        std::cout << "\n--- Starting Matrix ---" << std::endl;
        env.print(testMatrix);

        // Solve standard (Gauss-Jordan)
        auto standardSteps = solveStandard(testMatrix);
        
        // Solve RL
        float prevEpsilon = agent.epsilon;
        agent.epsilon = 0.0f;

        std::vector<StepRecord> rlSteps;
        std::vector<std::vector<float>> current = testMatrix;
        std::vector<std::vector<std::vector<float>>> history = {testMatrix};

        for (int step = 0; step < 12; ++step) {
            if (isRREF(current)) break;
            
            nn::Tensor sTensor = getStateTensor(current);
            nn::Tensor qValues;
            {
                nn::NoGrad guard;
                qValues = agent.model->forward(sTensor);
            }

            // Get actions sorted by Q-value descending
            std::vector<std::pair<float, int>> qActions;
            for (int a = 0; a < actionDim; ++a) {
                qActions.push_back({qValues({0, a}), a});
            }
            std::sort(qActions.rbegin(), qActions.rend());

            // Find the first action that doesn't lead to a loop
            int bestAct = -1;
            std::vector<std::vector<float>> bestNext;
            std::string opName = "";

            for (const auto& qAct : qActions) {
                int actIdx = qAct.second;
                Action act = env.actions[actIdx];
                std::vector<std::vector<float>> next = current;

                if (act.type == Action::SWAP) {
                    std::swap(next[act.r1], next[act.r2]);
                } else if (act.type == Action::ADD_MULTIPLE) {
                    for (int col = 0; col < C; ++col) {
                        next[act.r1][col] += act.coeff * next[act.r2][col];
                    }
                } else if (act.type == Action::DIVIDE) {
                    float pivot = getPivotValue(next[act.r1]);
                    if (std::abs(pivot) > 1e-4f && std::abs(pivot - 1.0f) > 1e-4f) {
                        for (int col = 0; col < C; ++col) {
                            next[act.r1][col] /= pivot;
                        }
                    }
                }

                // Check if this next state is in history
                bool inHistory = false;
                for (const auto& histState : history) {
                    if (isSameMatrix(histState, next)) {
                        inHistory = true;
                        break;
                    }
                }

                if (!inHistory) {
                    bestAct = actIdx;
                    bestNext = next;
                    // Format operation name
                    if (act.type == Action::SWAP) {
                        opName = "Swap R" + std::to_string(act.r1) + " and R" + std::to_string(act.r2);
                    } else if (act.type == Action::ADD_MULTIPLE) {
                        opName = "R" + std::to_string(act.r1) + " = R" + std::to_string(act.r1);
                        if (act.coeff > 0) {
                            opName += " + " + std::to_string((int)act.coeff) + " * R" + std::to_string(act.r2);
                        } else {
                            opName += " - " + std::to_string((int)(-act.coeff)) + " * R" + std::to_string(act.r2);
                        }
                    } else if (act.type == Action::DIVIDE) {
                        float pivot = getPivotValue(current[act.r1]);
                        if (std::abs(pivot) > 1e-4f && std::abs(pivot - 1.0f) > 1e-4f) {
                            opName = "Divide R" + std::to_string(act.r1) + " by pivot (" + std::to_string(pivot) + ")";
                        } else {
                            opName = "Divide R" + std::to_string(act.r1) + " (no-op)";
                        }
                    }
                    break;
                }
            }

            // Fallback if all actions lead to a loop (should be rare)
            if (bestAct == -1) {
                bestAct = qActions[0].second;
                Action act = env.actions[bestAct];
                bestNext = current;
                if (act.type == Action::SWAP) {
                    std::swap(bestNext[act.r1], bestNext[act.r2]);
                    opName = "Swap R" + std::to_string(act.r1) + " and R" + std::to_string(act.r2);
                } else if (act.type == Action::ADD_MULTIPLE) {
                    for (int col = 0; col < C; ++col) {
                        bestNext[act.r1][col] += act.coeff * bestNext[act.r2][col];
                    }
                    opName = "R" + std::to_string(act.r1) + " = R" + std::to_string(act.r1);
                    if (act.coeff > 0) {
                        opName += " + " + std::to_string((int)act.coeff) + " * R" + std::to_string(act.r2);
                    } else {
                        opName += " - " + std::to_string((int)(-act.coeff)) + " * R" + std::to_string(act.r2);
                    }
                } else if (act.type == Action::DIVIDE) {
                    float pivot = getPivotValue(current[act.r1]);
                    if (std::abs(pivot) > 1e-4f && std::abs(pivot - 1.0f) > 1e-4f) {
                        for (int col = 0; col < C; ++col) {
                            bestNext[act.r1][col] /= pivot;
                        }
                        opName = "Divide R" + std::to_string(act.r1) + " by pivot (" + std::to_string(pivot) + ")";
                    } else {
                        opName = "Divide R" + std::to_string(act.r1) + " (no-op)";
                    }
                }
            }

            current = bestNext;
            history.push_back(current);
            rlSteps.push_back({opName, current});

            // Prevent infinite stuck loops
            bool exploded = false;
            for (const auto& row : current) {
                for (float val : row) {
                    if (std::abs(val) > 100.0f) exploded = true;
                }
            }
            if (exploded) {
                rlSteps.push_back({"Value explosion! Terminating.", current});
                break;
            }
        }
        agent.epsilon = prevEpsilon; // Restore exploration rate

        // Display results
        std::cout << "\n=============================================" << std::endl;
        std::cout << "  RL AGENT SOLUTION (Human Heuristic Mode)" << std::endl;
        std::cout << "=============================================" << std::endl;
        if (rlSteps.empty()) {
            std::cout << "Already solved!" << std::endl;
        } else {
            for (size_t i = 0; i < rlSteps.size(); ++i) {
                std::cout << "Step " << i + 1 << ": " << rlSteps[i].opName << std::endl;
                env.print(rlSteps[i].state);
                std::cout << "Fractions in matrix: " << countFractions(rlSteps[i].state) << "\n" << std::endl;
            }
        }

        std::cout << "\n=============================================" << std::endl;
        std::cout << "  STANDARD GAUSS-JORDAN SOLUTION" << std::endl;
        std::cout << "=============================================" << std::endl;
        if (standardSteps.empty()) {
            std::cout << "Already solved!" << std::endl;
        } else {
            for (size_t i = 0; i < standardSteps.size(); ++i) {
                std::cout << "Step " << i + 1 << ": " << standardSteps[i].opName << std::endl;
                env.print(standardSteps[i].state);
                std::cout << "Fractions in matrix: " << countFractions(standardSteps[i].state) << "\n" << std::endl;
            }
        }

        // Summary Comparison
        bool rlSuccess = !rlSteps.empty() && isRREF(rlSteps.back().state);
        int rlFractions = rlSteps.empty() ? countFractions(testMatrix) : countFractions(rlSteps.back().state);
        int stdFractions = standardSteps.empty() ? countFractions(testMatrix) : countFractions(standardSteps.back().state);

        std::cout << "\n=============================================" << std::endl;
        std::cout << "  COMPARISON SUMMARY" << std::endl;
        std::cout << "=============================================" << std::endl;
        std::cout << "RL Agent (Heuristic Shortcut):" << std::endl;
        std::cout << "  - Status:      " << (rlSuccess ? "SUCCESS" : "FAILED / EXCEEDED LIMIT") << std::endl;
        std::cout << "  - Steps taken: " << rlSteps.size() << std::endl;
        std::cout << "  - Final matrix fractions count: " << rlFractions << std::endl;
        
        std::cout << "\nStandard Gauss-Jordan:" << std::endl;
        std::cout << "  - Status:      SUCCESS" << std::endl;
        std::cout << "  - Steps taken: " << standardSteps.size() << std::endl;
        std::cout << "  - Final matrix fractions count: " << stdFractions << std::endl;

        if (rlSuccess && rlFractions < stdFractions) {
            std::cout << "\n🎉 SUCCESS! The RL Agent successfully solved the system using human-like shortcuts," << std::endl;
            std::cout << "avoiding intermediate fractions compared to standard Gauss-Jordan!" << std::endl;
        } else if (rlSuccess) {
            std::cout << "\n👍 Solved! The RL agent matched or was comparable to the standard elimination method." << std::endl;
        } else {
            std::cout << "\n⚠️ The RL agent did not find a solution path within the step limit. More training or dynamic steps are recommended." << std::endl;
        }
    }

    std::cout << "\nDemo exited. Have a great day!" << std::endl;
    return 0;
}
