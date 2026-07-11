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

// Cards Representation (Leduc Hold'em):
// 6 cards total: 2 Jacks (rank 1), 2 Queens (rank 2), 2 Kings (rank 3)
// Represented as indices 0 to 5:
// Card 0, 1: Jack (Spade, Club)
// Card 2, 3: Queen (Spade, Club)
// Card 4, 5: King (Spade, Club)
// Rank calculation: (card % 3) + 1
// Suit calculation: (card < 3) ? "Spade" : "Club"

struct PokerAction {
    enum Type { FOLD = 0, CALL = 1, RAISE = 2 };
};

// Reinforcement Learning Environment: Leduc Hold'em
class LeducHoldemEnv {
public:
    std::vector<int> deck;
    int privateCards[2];
    int communityCard; // -1 if none
    int round; // 1 or 2
    int activePlayer; // 0 or 1
    int r1Raises;
    int r2Raises;
    int commitments[2];
    int pot;
    bool done;

    LeducHoldemEnv() {
        std::mt19937 tempRng(1337);
        reset(tempRng);
    }

    void reset(std::mt19937& rng) {
        deck = {0, 1, 2, 3, 4, 5};
        std::shuffle(deck.begin(), deck.end(), rng);
        privateCards[0] = deck[0];
        privateCards[1] = deck[1];
        communityCard = -1;
        round = 1;
        activePlayer = 0; // Player 0 starts Pre-flop
        r1Raises = 0;
        r2Raises = 0;
        commitments[0] = 1; // Ante
        commitments[1] = 1; // Ante
        pot = 2;
        done = false;
    }

    std::vector<bool> getValidActions() const {
        std::vector<bool> valid(3, true); // FOLD, CALL, RAISE
        
        // Cannot FOLD if check is free (equal commitments)
        int opp = 1 - activePlayer;
        if (commitments[opp] == commitments[activePlayer]) {
            valid[0] = false;
        }

        // Limit raises: maximum 2 raises per round
        int currentRaises = (round == 1) ? r1Raises : r2Raises;
        if (currentRaises >= 2) {
            valid[2] = false;
        }

        return valid;
    }

    std::pair<int, int> evaluateHand(int privateCard) const {
        int myRank = (privateCard % 3) + 1; // 1=Jack, 2=Queen, 3=King
        int commRank = (communityCard != -1) ? ((communityCard % 3) + 1) : -1;
        
        if (myRank == commRank) {
            return {100 + myRank, myRank}; // Pair
        }
        return {myRank, myRank}; // High Card
    }

    // Returns {reward_player_0, hand_ended}
    std::pair<float, bool> step(int action, std::mt19937& rng) {
        if (done) return {0.0f, true};

        int opp = 1 - activePlayer;
        int betSize = (round == 1) ? 1 : 2;

        if (action == 0) { // FOLD
            done = true;
            float reward0 = 0.0f;
            if (activePlayer == 0) {
                reward0 = -static_cast<float>(commitments[0]);
            } else {
                reward0 = static_cast<float>(commitments[1]);
            }
            return {reward0, true};
        } 
        
        if (action == 1) { // CHECK / CALL
            if (commitments[opp] > commitments[activePlayer]) {
                // CALL the bet
                int callAmount = commitments[opp] - commitments[activePlayer];
                commitments[activePlayer] += callAmount;
                pot += callAmount;
                
                // Round ends on call
                if (round == 1) {
                    round = 2;
                    communityCard = deck[2];
                    activePlayer = 0; // Player 0 starts Round 2
                } else {
                    done = true;
                    return {evaluateShowdown(), true};
                }
            } else {
                // CHECK
                if (activePlayer == 1) {
                    // Check-Check ends round
                    if (round == 1) {
                        round = 2;
                        communityCard = deck[2];
                        activePlayer = 0;
                    } else {
                        done = true;
                        return {evaluateShowdown(), true};
                    }
                } else {
                    activePlayer = 1;
                }
            }
        } 
        else if (action == 2) { // BET / RAISE
            int targetCommit = commitments[opp] + betSize;
            int addAmount = targetCommit - commitments[activePlayer];
            commitments[activePlayer] += addAmount;
            pot += addAmount;
            
            if (round == 1) {
                r1Raises++;
            } else {
                r2Raises++;
            }
            activePlayer = opp;
        }

        return {0.0f, false};
    }

    float evaluateShowdown() {
        auto score0 = evaluateHand(privateCards[0]);
        auto score1 = evaluateHand(privateCards[1]);
        
        if (score0.first > score1.first) {
            return static_cast<float>(commitments[1]);
        } else if (score1.first > score0.first) {
            return -static_cast<float>(commitments[0]);
        } else {
            return 0.0f; // Split pot
        }
    }
};

// Map Leduc environment state to flat 15-dimensional features
nn::Tensor getPokerStateTensor(const LeducHoldemEnv& env, int playerIndex) {
    nn::Tensor state({1, 15});
    
    // 1. One-hot private card rank (J=0, Q=1, K=2)
    int privRank = (env.privateCards[playerIndex] % 3);
    state({0, 0}) = (privRank == 0) ? 1.0f : 0.0f;
    state({0, 1}) = (privRank == 1) ? 1.0f : 0.0f;
    state({0, 2}) = (privRank == 2) ? 1.0f : 0.0f;

    // 2. One-hot community card rank (None=0, J=1, Q=2, K=3)
    if (env.communityCard == -1) {
        state({0, 3}) = 1.0f;
        state({0, 4}) = 0.0f;
        state({0, 5}) = 0.0f;
        state({0, 6}) = 0.0f;
    } else {
        int commRank = (env.communityCard % 3);
        state({0, 3}) = 0.0f;
        state({0, 4}) = (commRank == 0) ? 1.0f : 0.0f;
        state({0, 5}) = (commRank == 1) ? 1.0f : 0.0f;
        state({0, 6}) = (commRank == 2) ? 1.0f : 0.0f;
    }

    // 3. One-hot round (R1=0, R2=1)
    state({0, 7}) = (env.round == 1) ? 1.0f : 0.0f;
    state({0, 8}) = (env.round == 2) ? 1.0f : 0.0f;

    // 4. Raise counts
    state({0, 9}) = static_cast<float>(env.r1Raises);
    state({0, 10}) = static_cast<float>(env.r2Raises);

    // 5. Normalized chips and pot size
    state({0, 11}) = static_cast<float>(env.commitments[playerIndex]) / 10.0f;
    state({0, 12}) = static_cast<float>(env.commitments[1 - playerIndex]) / 10.0f;
    state({0, 13}) = static_cast<float>(env.pot) / 20.0f;

    // 6. Constraints
    bool callReq = (env.commitments[1 - playerIndex] > env.commitments[playerIndex]);
    state({0, 14}) = callReq ? 1.0f : 0.0f;

    return state;
}

// Experience transition struct
struct PokerTransition {
    nn::Tensor state;
    int action;
    float reward;
    nn::Tensor nextState;
    bool done;
    std::vector<bool> nextValidActions;
};

class PokerReplayBuffer {
public:
    size_t capacity;
    std::vector<PokerTransition> buffer;
    size_t writeIdx;

    explicit PokerReplayBuffer(size_t cap) : capacity(cap), writeIdx(0) {}

    void add(const PokerTransition& t) {
        if (buffer.size() < capacity) {
            buffer.push_back(t);
        } else {
            buffer[writeIdx] = t;
            writeIdx = (writeIdx + 1) % capacity;
        }
    }

    size_t size() const { return buffer.size(); }

    std::vector<PokerTransition> sample(int batchSize, std::mt19937& rng) {
        std::vector<PokerTransition> batch;
        batch.reserve(batchSize);
        std::uniform_int_distribution<size_t> dist(0, buffer.size() - 1);
        for (int i = 0; i < batchSize; ++i) {
            batch.push_back(buffer[dist(rng)]);
        }
        return batch;
    }
};

// DQN agent for Poker with Action Masking
class PokerDQNAgent {
public:
    std::shared_ptr<nn::Sequential> model;
    std::shared_ptr<nn::Sequential> targetModel;
    std::unique_ptr<nn::SGD> optimizer;
    PokerReplayBuffer replayBuffer;
    float epsilon;
    float epsilonDecay;
    float epsilonMin;
    float gamma;
    int stateDim;
    int actionDim;

    PokerDQNAgent(int sDim, int aDim, int maxEpisodes)
        : replayBuffer(20000), epsilon(1.0f), epsilonMin(0.05f), gamma(0.99f), stateDim(sDim), actionDim(aDim) {
        
        epsilonDecay = std::pow(0.05f, 1.0f / (maxEpisodes * 0.75f));
        int hiddenDim = 64;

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

        updateTargetWeights(*model, *targetModel);
        optimizer = std::make_unique<nn::SGD>(0.01f, 0.9f);
    }

    void updateTargetWeights(nn::Sequential& src, nn::Sequential& dst) {
        auto srcParams = src.parameters();
        auto dstParams = dst.parameters();
        for (size_t i = 0; i < srcParams.size(); ++i) {
            auto& srcTensor = *srcParams[i];
            auto& dstTensor = *dstParams[i];
            for (int idx = 0; idx < srcTensor.size(); ++idx) {
                dstTensor.rawData()[idx] = srcTensor.rawData()[idx];
            }
        }
    }

    int selectAction(const nn::Tensor& state, const std::vector<bool>& validActions, std::mt19937& rng) {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        if (dist(rng) < epsilon) {
            std::vector<int> valids;
            for (int a = 0; a < actionDim; ++a) {
                if (validActions[a]) valids.push_back(a);
            }
            std::uniform_int_distribution<int> actDist(0, valids.size() - 1);
            return valids[actDist(rng)];
        }
        return selectActionGreedy(state, validActions);
    }

    int selectActionGreedy(const nn::Tensor& state, const std::vector<bool>& validActions) {
        nn::Tensor qValues;
        {
            nn::NoGrad guard;
            qValues = model->forward(state);
        }
        int bestAct = -1;
        float maxQ = -1e9f;
        for (int a = 0; a < actionDim; ++a) {
            if (!validActions[a]) continue;
            if (qValues({0, a}) > maxQ) {
                maxQ = qValues({0, a});
                bestAct = a;
            }
        }
        return bestAct;
    }

    void train(int batchSize) {
        if (replayBuffer.size() < (size_t)batchSize) return;

        static thread_local std::mt19937 rng{std::random_device{}()};
        auto sampled = replayBuffer.sample(batchSize, rng);

        nn::Tensor states({batchSize, stateDim});
        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < stateDim; ++j) {
                states({i, j}) = sampled[i].state({0, j});
            }
        }

        nn::Tensor qValues = model->forward(states);

        nn::Tensor nextStates({batchSize, stateDim});
        for (int i = 0; i < batchSize; ++i) {
            for (int j = 0; j < stateDim; ++j) {
                nextStates({i, j}) = sampled[i].nextState({0, j});
            }
        }

        nn::Tensor nextQValues;
        {
            nn::NoGrad guard;
            nextQValues = targetModel->forward(nextStates);
        }

        nn::Tensor targets = qValues.clone();
        for (int i = 0; i < batchSize; ++i) {
            float target = sampled[i].reward;
            if (!sampled[i].done) {
                float maxNextQ = -1e9f;
                for (int a = 0; a < actionDim; ++a) {
                    if (sampled[i].nextValidActions[a]) {
                        maxNextQ = std::max(maxNextQ, nextQValues({i, a}));
                    }
                }
                if (maxNextQ > -1e8f) {
                    target += gamma * maxNextQ;
                }
            }
            targets({i, sampled[i].action}) = target;
        }

        nn::MSELoss lossFn;
        nn::Tensor loss = lossFn.forward(qValues, targets);
        loss.backward();

        auto params = model->parameters();
        optimizer->step(params);
        optimizer->zeroGrad(params);
    }
};

// Training Loop: Turn-based Self-Play DQN
void trainPokerAgent(PokerDQNAgent& agent, int numEpisodes, std::mt19937& rng) {
    LeducHoldemEnv env;
    int batchSize = 64;
    int targetUpdateFreq = 250;
    
    std::cout << "Starting self-play DQN training for " << numEpisodes << " episodes..." << std::endl;
    auto startTime = std::chrono::high_resolution_clock::now();

    for (int ep = 0; ep < numEpisodes; ++ep) {
        if (g_stopRLTraining) break;

        env.reset(rng);

        nn::Tensor pendingStates[2] = { nn::Tensor({1, 15}), nn::Tensor({1, 15}) };
        int pendingActions[2] = { -1, -1 };
        bool hasPending[2] = { false, false };

        while (!env.done) {
            int p = env.activePlayer;
            nn::Tensor s = getPokerStateTensor(env, p);
            auto valids = env.getValidActions();

            if (hasPending[p]) {
                agent.replayBuffer.add({
                    pendingStates[p],
                    pendingActions[p],
                    0.0f,
                    s,
                    false,
                    valids
                });
            }

            int action = agent.selectAction(s, valids, rng);

            pendingStates[p] = s;
            pendingActions[p] = action;
            hasPending[p] = true;

            auto [reward0, handEnded] = env.step(action, rng);

            if (handEnded) {
                nn::Tensor termS = getPokerStateTensor(env, p);
                std::vector<bool> dummyValids(3, false);

                if (hasPending[0]) {
                    agent.replayBuffer.add({
                        pendingStates[0],
                        pendingActions[0],
                        reward0,
                        termS,
                        true,
                        dummyValids
                    });
                }
                if (hasPending[1]) {
                    agent.replayBuffer.add({
                        pendingStates[1],
                        pendingActions[1],
                        -reward0,
                        termS,
                        true,
                        dummyValids
                    });
                }
            }
        }

        agent.epsilon = std::max(agent.epsilonMin, agent.epsilon * agent.epsilonDecay);

        if (agent.replayBuffer.size() >= (size_t)batchSize) {
            agent.train(batchSize);
        }

        if ((ep + 1) % targetUpdateFreq == 0) {
            agent.updateTargetWeights(*agent.model, *agent.targetModel);
        }

        if ((ep + 1) % 1000 == 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::high_resolution_clock::now() - startTime).count();
            std::cout << "Episode " << ep + 1 << " / " << numEpisodes 
                      << " | Epsilon: " << std::fixed << std::setprecision(3) << agent.epsilon
                      << " | Buffer: " << agent.replayBuffer.size()
                      << " | Elapsed: " << elapsed << "s" << std::endl;
        }
    }
}

// Bot Evaluator Utilities
int selectRandomAction(const std::vector<bool>& valids, std::mt19937& rng) {
    std::vector<int> choices;
    for (int a = 0; a < 3; ++a) {
        if (valids[a]) choices.push_back(a);
    }
    std::uniform_int_distribution<int> dist(0, choices.size() - 1);
    return choices[dist(rng)];
}

int selectHeuristicAction(const LeducHoldemEnv& env, int playerIdx, std::mt19937& rng) {
    auto valids = env.getValidActions();
    int privRank = (env.privateCards[playerIdx] % 3) + 1;
    bool callReq = (env.commitments[1 - playerIdx] > env.commitments[playerIdx]);
    
    if (env.communityCard != -1) {
        int commRank = (env.communityCard % 3) + 1;
        if (privRank == commRank) {
            return valids[2] ? 2 : 1; // Raise pair
        }
        if (privRank == 3) {
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            if (dist(rng) < 0.6f && valids[2]) return 2;
            return 1;
        } else if (privRank == 2) {
            return 1;
        } else {
            return callReq ? 0 : 1;
        }
    } else {
        if (privRank == 3) {
            return valids[2] ? 2 : 1;
        } else if (privRank == 2) {
            return 1;
        } else {
            if (callReq) {
                std::uniform_real_distribution<float> dist(0.0f, 1.0f);
                if (dist(rng) < 0.8f) return 0; // fold 80%
                return 1; // call 20%
            }
            return 1;
        }
    }
}

// Showdown card print helper
std::string cardString(int card) {
    if (card == -1) return "[Hidden]";
    std::string rankStr = "";
    int rank = card % 3;
    if (rank == 0) rankStr = "J";
    else if (rank == 1) rankStr = "Q";
    else rankStr = "K";
    
    std::string suitStr = (card < 3) ? "♠" : "♣";
    return "[" + rankStr + suitStr + "]";
}

// Evaluate agent against baselines
void evaluateAgent(PokerDQNAgent& agent, int numHands, std::mt19937& rng) {
    std::cout << "\nEvaluating Q-learning Poker Agent against baselines (" << numHands << " hands)..." << std::endl;

    // 1. Vs. Random
    {
        LeducHoldemEnv env;
        float totalProfit = 0.0f;
        int agentWins = 0;
        int opponentWins = 0;
        int ties = 0;

        for (int h = 0; h < numHands; ++h) {
            env.reset(rng);
            int agentSide = h % 2;

            while (!env.done) {
                int active = env.activePlayer;
                auto valids = env.getValidActions();
                int action = -1;

                if (active == agentSide) {
                    nn::Tensor s = getPokerStateTensor(env, agentSide);
                    action = agent.selectActionGreedy(s, valids);
                } else {
                    action = selectRandomAction(valids, rng);
                }
                env.step(action, rng);
            }

            float pay0 = env.evaluateShowdown();
            float agentProfit = (agentSide == 0) ? pay0 : -pay0;
            totalProfit += agentProfit;

            if (agentProfit > 0.05f) agentWins++;
            else if (agentProfit < -0.05f) opponentWins++;
            else ties++;
        }

        std::cout << "---------------------------------------------" << std::endl;
        std::cout << "Agent vs. RANDOM BOT:" << std::endl;
        std::cout << "  Average Profit: " << std::fixed << std::setprecision(3) << (totalProfit / numHands) << " chips/hand" << std::endl;
        std::cout << "  Record: " << agentWins << " Wins, " << opponentWins << " Losses, " << ties << " Ties" << std::endl;
        std::cout << "  Win Rate (excl. ties): " << (static_cast<float>(agentWins) / (agentWins + opponentWins) * 100.0f) << "%" << std::endl;
    }

    // 2. Vs. Heuristic
    {
        LeducHoldemEnv env;
        float totalProfit = 0.0f;
        int agentWins = 0;
        int opponentWins = 0;
        int ties = 0;

        for (int h = 0; h < numHands; ++h) {
            env.reset(rng);
            int agentSide = h % 2;

            while (!env.done) {
                int active = env.activePlayer;
                auto valids = env.getValidActions();
                int action = -1;

                if (active == agentSide) {
                    nn::Tensor s = getPokerStateTensor(env, agentSide);
                    action = agent.selectActionGreedy(s, valids);
                } else {
                    action = selectHeuristicAction(env, 1 - agentSide, rng);
                }
                env.step(action, rng);
            }

            float pay0 = env.evaluateShowdown();
            float agentProfit = (agentSide == 0) ? pay0 : -pay0;
            totalProfit += agentProfit;

            if (agentProfit > 0.05f) agentWins++;
            else if (agentProfit < -0.05f) opponentWins++;
            else ties++;
        }

        std::cout << "---------------------------------------------" << std::endl;
        std::cout << "Agent vs. HEURISTIC BOT:" << std::endl;
        std::cout << "  Average Profit: " << std::fixed << std::setprecision(3) << (totalProfit / numHands) << " chips/hand" << std::endl;
        std::cout << "  Record: " << agentWins << " Wins, " << opponentWins << " Losses, " << ties << " Ties" << std::endl;
        std::cout << "  Win Rate (excl. ties): " << (static_cast<float>(agentWins) / (agentWins + opponentWins) * 100.0f) << "%" << std::endl;
        std::cout << "---------------------------------------------" << std::endl;
    }
}

// Interactive Mode
void playInteractive(PokerDQNAgent& agent, std::mt19937& rng) {
    std::cout << "\n=============================================" << std::endl;
    std::cout << "  Interactive Mode: Heads-Up Leduc Hold'em" << std::endl;
    std::cout << "=============================================" << std::endl;
    std::cout << "You will play against the trained DQN Agent." << std::endl;
    std::cout << "Card Symbols: J=Jack, Q=Queen, K=King" << std::endl;
    std::cout << "Suits: ♠ (Spade), ♣ (Club)" << std::endl;
    std::cout << "=============================================" << std::endl;

    LeducHoldemEnv env;
    std::uniform_int_distribution<int> sideDist(0, 1);
    
    while (true) {
        std::cout << "\nStarting new hand..." << std::endl;
        env.reset(rng);
        int humanSide = sideDist(rng);
        int agentSide = 1 - humanSide;

        std::cout << "You are Player " << humanSide << ". DQN Agent is Player " << agentSide << "." << std::endl;
        std::cout << "Your private card: " << cardString(env.privateCards[humanSide]) << std::endl;
        std::cout << "Antes posted. Pot: " << env.pot << " chips." << std::endl;

        while (!env.done) {
            int active = env.activePlayer;
            auto valids = env.getValidActions();

            if (env.communityCard != -1) {
                std::cout << "\n[Round 2] Community Card: " << cardString(env.communityCard) << " | Pot: " << env.pot << " chips" << std::endl;
            }

            if (active == humanSide) {
                std::cout << "\nYour Turn! Select Action:" << std::endl;
                if (valids[0]) std::cout << "0. Fold" << std::endl;
                std::cout << "1. Check / Call (commit to match opponent's " << env.commitments[agentSide] << " chips)" << std::endl;
                if (valids[2]) std::cout << "2. Bet / Raise (bet size " << ((env.round == 1) ? 1 : 2) << " chips)" << std::endl;
                
                int choice = -1;
                while (true) {
                    std::cout << "Enter Choice: ";
                    if (!(std::cin >> choice)) {
                        std::cin.clear();
                        std::cin.ignore(10000, '\n');
                        continue;
                    }
                    if (choice >= 0 && choice < 3 && valids[choice]) break;
                    std::cout << "Invalid action. Try again." << std::endl;
                }

                env.step(choice, rng);
                std::cout << "You chose: " << (choice == 0 ? "Fold" : (choice == 1 ? "Check/Call" : "Bet/Raise")) << std::endl;
                
            } else {
                nn::Tensor s = getPokerStateTensor(env, agentSide);
                int action = agent.selectActionGreedy(s, valids);
                env.step(action, rng);
                std::cout << "Agent chose: " << (action == 0 ? "Fold" : (action == 1 ? "Check/Call" : "Bet/Raise")) << std::endl;
            }
        }

        std::cout << "\n--- Hand Finished ---" << std::endl;
        std::cout << "Your private card: " << cardString(env.privateCards[humanSide]) << std::endl;
        std::cout << "Agent's private card: " << cardString(env.privateCards[agentSide]) << std::endl;
        if (env.communityCard != -1) {
            std::cout << "Community Card: " << cardString(env.communityCard) << std::endl;
        }
        
        float finalPay0 = env.evaluateShowdown();
        float humanProfit = (humanSide == 0) ? finalPay0 : -finalPay0;
        
        if (humanProfit > 0.05f) {
            std::cout << "🎉 You won " << humanProfit << " chips!" << std::endl;
        } else if (humanProfit < -0.05f) {
            std::cout << "🤖 DQN Agent won " << -humanProfit << " chips!" << std::endl;
        } else {
            std::cout << "🤝 Split pot! No winner." << std::endl;
        }

        std::cout << "\nPlay another hand? (y/n): ";
        char playAgain;
        std::cin >> playAgain;
        if (playAgain != 'y' && playAgain != 'Y') {
            break;
        }
    }
    std::cout << "\nExiting Interactive Mode." << std::endl;
}

int main() {
    nn::Device::setActive(nn::Device::cpu());
    std::signal(SIGINT, handleRLSigInt);
    std::mt19937 rng(42);

    std::cout << "==========================================================" << std::endl;
    std::cout << "   Poker DQN Reinforcement Learning Demo (Leduc Hold'em)" << std::endl;
    std::cout << "==========================================================" << std::endl;
    std::cout << "This agent learns optimal betting, calling, and folding" << std::endl;
    std::cout << "policies via self-play without any external guidance!" << std::endl;
    std::cout << "==========================================================" << std::endl;

    int numEpisodes = 25000;
    std::cout << "Enter training episodes (default 25000): ";
    std::string input;
    std::getline(std::cin, input);
    if (!input.empty()) {
        std::stringstream ss(input);
        ss >> numEpisodes;
    }

    PokerDQNAgent agent(15, 3, numEpisodes);
    trainPokerAgent(agent, numEpisodes, rng);

    evaluateAgent(agent, 1000, rng);

    while (true) {
        std::cout << "\n=============================================" << std::endl;
        std::cout << "  Menu" << std::endl;
        std::cout << "=============================================" << std::endl;
        std::cout << "1. Play interactive game against DQN agent" << std::endl;
        std::cout << "2. Re-evaluate agent against baselines" << std::endl;
        std::cout << "3. Exit" << std::endl;
        std::cout << "Choice [1-3]: ";
        
        int choice = 3;
        if (!(std::cin >> choice)) {
            std::cin.clear();
            std::cin.ignore(10000, '\n');
            continue;
        }
        
        if (choice == 1) {
            playInteractive(agent, rng);
        } else if (choice == 2) {
            evaluateAgent(agent, 1000, rng);
        } else {
            break;
        }
    }

    std::cout << "\nExiting. Good game!" << std::endl;
    return 0;
}
