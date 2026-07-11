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

struct HandValue {
    int category; // 0 to 8 (High Card to Straight Flush)
    std::vector<int> values; // tie breakers sorted by importance

    bool operator>(const HandValue& other) const {
        if (category != other.category) return category > other.category;
        return values > other.values;
    }
    bool operator==(const HandValue& other) const {
        return category == other.category && values == other.values;
    }
};

// Scores a 5-card combination
HandValue evaluate5CardHand(const std::vector<int>& cards) {
    std::vector<int> ranks(5);
    std::vector<int> suits(5);
    for (int i = 0; i < 5; ++i) {
        ranks[i] = cards[i] % 13;
        suits[i] = cards[i] / 13;
    }
    
    std::sort(ranks.begin(), ranks.end(), std::greater<int>());
    
    bool isFlush = true;
    for (int i = 1; i < 5; ++i) {
        if (suits[i] != suits[0]) {
            isFlush = false;
            break;
        }
    }
    
    bool isStraight = false;
    if (ranks[0] - ranks[4] == 4 && 
        ranks[0] != ranks[1] && ranks[1] != ranks[2] && ranks[2] != ranks[3] && ranks[3] != ranks[4]) {
        isStraight = true;
    }
    
    bool isAceLowStraight = false;
    if (ranks[0] == 12 && ranks[1] == 3 && ranks[2] == 2 && ranks[3] == 1 && ranks[4] == 0) {
        isAceLowStraight = true;
        isStraight = true;
    }
    
    if (isFlush && isStraight) {
        int highCard = isAceLowStraight ? 3 : ranks[0];
        return {8, {highCard}};
    }
    
    std::vector<int> freq(13, 0);
    for (int r : ranks) freq[r]++;
    
    std::vector<std::pair<int, int>> counts;
    for (int r = 0; r < 13; ++r) {
        if (freq[r] > 0) {
            counts.push_back({freq[r], r});
        }
    }
    std::sort(counts.begin(), counts.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second > b.second;
    });
    
    if (counts[0].first == 4) {
        return {7, {counts[0].second, counts[1].second}};
    }
    if (counts[0].first == 3 && counts[1].first == 2) {
        return {6, {counts[0].second, counts[1].second}};
    }
    if (isFlush) {
        return {5, ranks};
    }
    if (isStraight) {
        int highCard = isAceLowStraight ? 3 : ranks[0];
        return {4, {highCard}};
    }
    if (counts[0].first == 3) {
        return {3, {counts[0].second, counts[1].second, counts[2].second}};
    }
    if (counts[0].first == 2 && counts[1].first == 2) {
        return {2, {counts[0].second, counts[1].second, counts[2].second}};
    }
    if (counts[0].first == 2) {
        return {1, {counts[0].second, counts[1].second, counts[2].second, counts[3].second}};
    }
    return {0, ranks};
}

// Selects the best 5-card combination from 7 cards
HandValue evaluate7CardHand(const std::vector<int>& cards7) {
    HandValue bestValue = {-1, {}};
    for (int i = 0; i < 7; ++i) {
        for (int j = i + 1; j < 7; ++j) {
            std::vector<int> hand5;
            for (int k = 0; k < 7; ++k) {
                if (k != i && k != j) {
                    hand5.push_back(cards7[k]);
                }
            }
            HandValue val = evaluate5CardHand(hand5);
            if (bestValue.category == -1 || val > bestValue) {
                bestValue = val;
            }
        }
    }
    return bestValue;
}

// Monte Carlo simulator to compute hand equity
float estimateEquity(const std::vector<int>& privateCards, const std::vector<int>& communityCards, std::mt19937& rng) {
    std::vector<bool> inUse(52, false);
    for (int c : privateCards) inUse[c] = true;
    for (int c : communityCards) inUse[c] = true;
    
    std::vector<int> remaining;
    for (int c = 0; c < 52; ++c) {
        if (!inUse[c]) remaining.push_back(c);
    }
    
    int wins = 0;
    int rollouts = 50;
    
    for (int r = 0; r < rollouts; ++r) {
        std::vector<int> remCopy = remaining;
        std::shuffle(remCopy.begin(), remCopy.end(), rng);
        
        std::vector<int> oppPrivate = { remCopy[0], remCopy[1] };
        
        std::vector<int> finalComm = communityCards;
        int idx = 2;
        while (finalComm.size() < 5) {
            finalComm.push_back(remCopy[idx++]);
        }
        
        std::vector<int> my7 = finalComm;
        my7.push_back(privateCards[0]);
        my7.push_back(privateCards[1]);
        auto myVal = evaluate7CardHand(my7);
        
        std::vector<int> opp7 = finalComm;
        opp7.push_back(oppPrivate[0]);
        opp7.push_back(oppPrivate[1]);
        auto oppVal = evaluate7CardHand(opp7);
        
        if (myVal > oppVal) {
            wins += 2;
        } else if (myVal == oppVal) {
            wins += 1;
        }
    }
    return static_cast<float>(wins) / (2.0f * rollouts);
}

// Current best hand category before showdown
float getCurrentHandCategory(const std::vector<int>& priv, const std::vector<int>& comm) {
    std::vector<int> allCards = priv;
    for (int c : comm) allCards.push_back(c);
    
    if (allCards.size() < 5) {
        if (priv[0] % 13 == priv[1] % 13) return 1.0f; // Pair
        return 0.0f; // High Card
    }
    
    HandValue bestVal = {-1, {}};
    int n = allCards.size();
    for (int i0 = 0; i0 < n; ++i0) {
        for (int i1 = i0 + 1; i1 < n; ++i1) {
            for (int i2 = i1 + 1; i2 < n; ++i2) {
                for (int i3 = i2 + 1; i3 < n; ++i3) {
                    for (int i4 = i3 + 1; i4 < n; ++i4) {
                        std::vector<int> hand5 = { allCards[i0], allCards[i1], allCards[i2], allCards[i3], allCards[i4] };
                        HandValue val = evaluate5CardHand(hand5);
                        if (bestVal.category == -1 || val > bestVal) {
                            bestVal = val;
                        }
                    }
                }
            }
        }
    }
    return static_cast<float>(bestVal.category);
}

// Heads-Up Limit Texas Hold'em Environment
class TexasHoldemEnv {
public:
    std::vector<int> deck;
    std::vector<int> privateCards[2];
    std::vector<int> communityCards;
    int round; // 1: Pre-flop, 2: Flop, 3: Turn, 4: River
    int activePlayer;
    int raisesInRound;
    int commitments[2];
    int pot;
    bool done;
    bool hasActed[2];

    TexasHoldemEnv() {
        std::mt19937 tempRng(1337);
        reset(tempRng);
    }

    void reset(std::mt19937& rng) {
        deck.resize(52);
        for (int i = 0; i < 52; ++i) deck[i] = i;
        std::shuffle(deck.begin(), deck.end(), rng);
        
        privateCards[0] = { deck[0], deck[1] };
        privateCards[1] = { deck[2], deck[3] };
        communityCards.clear();
        
        round = 1;
        raisesInRound = 0;
        commitments[0] = 1; // Small Blind
        commitments[1] = 2; // Big Blind
        pot = 3;
        activePlayer = 0; // SB acts first pre-flop
        done = false;

        hasActed[0] = false;
        hasActed[1] = false;
    }

    std::vector<bool> getValidActions() const {
        std::vector<bool> valid(3, true); // FOLD, CALL, RAISE
        
        int opp = 1 - activePlayer;
        if (commitments[opp] == commitments[activePlayer]) {
            valid[0] = false; // Check is free
        }
        
        if (raisesInRound >= 3) {
            valid[2] = false; // Max 3 raises per round
        }
        return valid;
    }

    std::pair<float, bool> step(int action, std::mt19937& rng) {
        if (done) return {0.0f, true};

        int opp = 1 - activePlayer;
        int betSize = (round <= 2) ? 2 : 4; // limit stakes
        hasActed[activePlayer] = true;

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
                int callAmount = commitments[opp] - commitments[activePlayer];
                commitments[activePlayer] += callAmount;
                pot += callAmount;
                
                if (hasActed[opp]) {
                    transitionToNextRound(rng);
                } else {
                    activePlayer = opp;
                }
            } else {
                if (hasActed[opp]) {
                    transitionToNextRound(rng);
                } else {
                    activePlayer = opp;
                }
            }
        } 
        else if (action == 2) { // BET / RAISE
            int targetCommit = commitments[opp] + betSize;
            int addAmount = targetCommit - commitments[activePlayer];
            commitments[activePlayer] += addAmount;
            pot += addAmount;
            
            raisesInRound++;
            activePlayer = opp;
        }

        if (done) {
            return {evaluateShowdown(), true};
        }
        return {0.0f, false};
    }

    void transitionToNextRound(std::mt19937& rng) {
        raisesInRound = 0;
        hasActed[0] = false;
        hasActed[1] = false;

        if (round == 1) {
            communityCards = { deck[4], deck[5], deck[6] }; // Flop
            round = 2;
            activePlayer = 1; // BB acts first post-flop
        } else if (round == 2) {
            communityCards.push_back(deck[7]); // Turn
            round = 3;
            activePlayer = 1;
        } else if (round == 3) {
            communityCards.push_back(deck[8]); // River
            round = 4;
            activePlayer = 1;
        } else {
            done = true;
        }
    }

    float evaluateShowdown() {
        std::vector<int> my7 = communityCards;
        my7.push_back(privateCards[0][0]);
        my7.push_back(privateCards[0][1]);
        
        std::vector<int> opp7 = communityCards;
        opp7.push_back(privateCards[1][0]);
        opp7.push_back(privateCards[1][1]);
        
        auto val0 = evaluate7CardHand(my7);
        auto val1 = evaluate7CardHand(opp7);
        
        if (val0 > val1) {
            return static_cast<float>(commitments[1]);
        } else if (val1 > val0) {
            return -static_cast<float>(commitments[0]);
        } else {
            return 0.0f;
        }
    }
};

// Generates 11-dimensional input feature vector for playerIndex
nn::Tensor getPokerStateTensor(TexasHoldemEnv& env, int playerIndex, std::mt19937& rng) {
    nn::Tensor state({1, 11});
    
    // 1. Hand equity win probability via fast rollout
    state({0, 0}) = estimateEquity(env.privateCards[playerIndex], env.communityCards, rng);

    // 2. Round status (Pre-flop, Flop, Turn, River)
    state({0, 1}) = (env.round == 1) ? 1.0f : 0.0f;
    state({0, 2}) = (env.round == 2) ? 1.0f : 0.0f;
    state({0, 3}) = (env.round == 3) ? 1.0f : 0.0f;
    state({0, 4}) = (env.round == 4) ? 1.0f : 0.0f;

    // 3. Normalized commitments
    state({0, 5}) = static_cast<float>(env.commitments[playerIndex]) / 20.0f;
    state({0, 6}) = static_cast<float>(env.commitments[1 - playerIndex]) / 20.0f;
    state({0, 7}) = static_cast<float>(env.pot) / 40.0f;

    // 4. Normalized raise stakes and caps
    int opp = 1 - playerIndex;
    state({0, 8}) = (env.commitments[opp] > env.commitments[playerIndex]) ?
                    (static_cast<float>(env.commitments[opp] - env.commitments[playerIndex]) / 4.0f) : 0.0f;
    state({0, 9}) = static_cast<float>(env.raisesInRound) / 3.0f;

    // 5. Current best hand category normalized
    state({0, 10}) = getCurrentHandCategory(env.privateCards[playerIndex], env.communityCards) / 8.0f;

    return state;
}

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
        : replayBuffer(20000), epsilon(1.0f), epsilonMin(0.05f), gamma(0.95f), stateDim(sDim), actionDim(aDim) {
        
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

// Forward declarations for helper functions
int selectRandomAction(const std::vector<bool>& valids, std::mt19937& rng);
int selectHeuristicAction(TexasHoldemEnv& env, int playerIdx, std::mt19937& rng);

// Turn-based Multi-Agent Self-Play Training Loop
void trainPokerAgent(PokerDQNAgent& agent, int numEpisodes, std::mt19937& rng) {
    TexasHoldemEnv env;
    int batchSize = 64;
    int targetUpdateFreq = 250;
    
    std::cout << "Starting self-play DQN training for " << numEpisodes << " episodes..." << std::endl;
    auto startTime = std::chrono::high_resolution_clock::now();

    for (int ep = 0; ep < numEpisodes; ++ep) {
        if (g_stopRLTraining) break;

        env.reset(rng);

        nn::Tensor pendingStates[2] = { nn::Tensor({1, 11}), nn::Tensor({1, 11}) };
        int pendingActions[2] = { -1, -1 };
        bool hasPending[2] = { false, false };

        while (!env.done) {
            int p = env.activePlayer;
            nn::Tensor s = getPokerStateTensor(env, p, rng);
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

            int action = -1;
            std::uniform_real_distribution<float> exploreDist(0.0f, 1.0f);
            if (exploreDist(rng) < agent.epsilon) {
                std::uniform_real_distribution<float> choiceDist(0.0f, 1.0f);
                if (choiceDist(rng) < 0.5f) {
                    action = selectHeuristicAction(env, p, rng);
                } else {
                    action = selectRandomAction(valids, rng);
                }
            } else {
                action = agent.selectActionGreedy(s, valids);
            }

            pendingStates[p] = s;
            pendingActions[p] = action;
            hasPending[p] = true;

            auto [reward0, handEnded] = env.step(action, rng);

            if (handEnded) {
                nn::Tensor termS = getPokerStateTensor(env, p, rng);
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
            for (int t = 0; t < 4; ++t) {
                agent.train(batchSize);
            }
        }

        if ((ep + 1) % targetUpdateFreq == 0) {
            agent.updateTargetWeights(*agent.model, *agent.targetModel);
        }

        if ((ep + 1) % 500 == 0) {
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

int selectHeuristicAction(TexasHoldemEnv& env, int playerIdx, std::mt19937& rng) {
    auto valids = env.getValidActions();
    float winProb = estimateEquity(env.privateCards[playerIdx], env.communityCards, rng);
    bool callReq = (env.commitments[1 - playerIdx] > env.commitments[playerIdx]);
    
    if (winProb > 0.65f) {
        return valids[2] ? 2 : 1; // Bet/Raise aggressively
    } else if (winProb > 0.45f) {
        return 1; // passive call/check
    } else {
        if (callReq) {
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            if (dist(rng) < 0.90f) return 0; // fold 90%
            return 1; // call 10% (bluff)
        }
        return 1;
    }
}

// Card print unicode mapping
std::string cardString(int card) {
    if (card == -1) return "[Hidden]";
    std::string rankStr = "";
    int rank = card % 13;
    if (rank < 8) rankStr = std::to_string(rank + 2);
    else if (rank == 8) rankStr = "10";
    else if (rank == 9) rankStr = "J";
    else if (rank == 10) rankStr = "Q";
    else if (rank == 11) rankStr = "K";
    else rankStr = "A";
    
    int suit = card / 13;
    std::string suitStr = "";
    if (suit == 0) suitStr = "♠";
    else if (suit == 1) suitStr = "♥";
    else if (suit == 2) suitStr = "♦";
    else suitStr = "♣";
    
    return "[" + rankStr + suitStr + "]";
}

// Evaluate agent against baselines
void evaluateAgent(PokerDQNAgent& agent, int numHands, std::mt19937& rng) {
    std::cout << "\nEvaluating Q-learning Poker Agent against baselines (" << numHands << " hands)..." << std::endl;

    // 1. Vs. Random Bot
    {
        TexasHoldemEnv env;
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
                    nn::Tensor s = getPokerStateTensor(env, agentSide, rng);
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

    // 2. Vs. Heuristic Bot
    {
        TexasHoldemEnv env;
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
                    nn::Tensor s = getPokerStateTensor(env, agentSide, rng);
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

// Hand description formatter
std::string getHandDesc(int cat) {
    if (cat == 8) return "Straight Flush";
    if (cat == 7) return "Four of a Kind";
    if (cat == 6) return "Full House";
    if (cat == 5) return "Flush";
    if (cat == 4) return "Straight";
    if (cat == 3) return "Three of a Kind";
    if (cat == 2) return "Two Pair";
    if (cat == 1) return "One Pair";
    return "High Card";
}

// Interactive Play Loop
void playInteractive(PokerDQNAgent& agent, std::mt19937& rng) {
    std::cout << "\n=============================================" << std::endl;
    std::cout << "  Interactive Mode: Heads-Up Texas Hold'em" << std::endl;
    std::cout << "=============================================" << std::endl;
    std::cout << "You will play against the trained DQN Agent." << std::endl;
    std::cout << "Blinds: SB=1 chip, BB=2 chips." << std::endl;
    std::cout << "Limit Stakes: 2 chips preflop/flop, 4 chips turn/river." << std::endl;
    std::cout << "=============================================" << std::endl;

    TexasHoldemEnv env;
    std::uniform_int_distribution<int> sideDist(0, 1);
    
    while (true) {
        std::cout << "\nStarting new hand..." << std::endl;
        env.reset(rng);
        int humanSide = sideDist(rng);
        int agentSide = 1 - humanSide;

        std::cout << "You are Player " << humanSide << ". DQN Agent is Player " << agentSide << "." << std::endl;
        std::cout << "Your private cards: " << cardString(env.privateCards[humanSide][0]) 
                  << " " << cardString(env.privateCards[humanSide][1]) << std::endl;
        std::cout << "Antes/Blinds posted. Pot: " << env.pot << " chips." << std::endl;

        while (!env.done) {
            int active = env.activePlayer;
            auto valids = env.getValidActions();

            if (!env.communityCards.empty()) {
                std::cout << "\n[Community Cards]: ";
                for (int c : env.communityCards) {
                    std::cout << cardString(c) << " ";
                }
                std::cout << " | Pot: " << env.pot << " chips" << std::endl;
            }

            if (active == humanSide) {
                float equity = estimateEquity(env.privateCards[humanSide], env.communityCards, rng);
                std::cout << "\nYour Turn! (Estimated Win Equity: " << std::fixed << std::setprecision(1) << (equity * 100.0f) << "%)" << std::endl;
                if (valids[0]) std::cout << "0. Fold" << std::endl;
                std::cout << "1. Check / Call (commit to match opponent's " << env.commitments[agentSide] << " chips)" << std::endl;
                if (valids[2]) std::cout << "2. Bet / Raise (size " << ((env.round <= 2) ? 2 : 4) << " chips)" << std::endl;
                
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
                nn::Tensor s = getPokerStateTensor(env, agentSide, rng);
                int action = agent.selectActionGreedy(s, valids);
                env.step(action, rng);
                std::cout << "Agent chose: " << (action == 0 ? "Fold" : (action == 1 ? "Check/Call" : "Bet/Raise")) << std::endl;
            }
        }

        std::cout << "\n--- Hand Finished ---" << std::endl;
        std::cout << "Your private cards: " << cardString(env.privateCards[humanSide][0]) << " " << cardString(env.privateCards[humanSide][1]) << std::endl;
        std::cout << "Agent's private cards: " << cardString(env.privateCards[agentSide][0]) << " " << cardString(env.privateCards[agentSide][1]) << std::endl;
        
        if (!env.communityCards.empty()) {
            std::cout << "Community Cards: ";
            for (int c : env.communityCards) std::cout << cardString(c) << " ";
            std::cout << std::endl;
        }
        
        float finalPay0 = env.evaluateShowdown();
        float humanProfit = (humanSide == 0) ? finalPay0 : -finalPay0;
        
        // Output showdown hand ranks if showdown occurred
        if (env.communityCards.size() == 5 && finalPay0 != -99.0f) { // fold would not reach 5 comm without check calls but if they reached showdown:
            std::vector<int> my7 = env.communityCards;
            my7.push_back(env.privateCards[humanSide][0]);
            my7.push_back(env.privateCards[humanSide][1]);
            
            std::vector<int> opp7 = env.communityCards;
            opp7.push_back(env.privateCards[agentSide][0]);
            opp7.push_back(env.privateCards[agentSide][1]);
            
            auto valMy = evaluate7CardHand(my7);
            auto valOpp = evaluate7CardHand(opp7);
            std::cout << "Your Best Combination: " << getHandDesc(valMy.category) << std::endl;
            std::cout << "Agent's Best Combination: " << getHandDesc(valOpp.category) << std::endl;
        }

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
    std::signal(SIGINT, handleRLSigInt);
    std::mt19937 rng(42);
    nn::Device::setActive(nn::Device::cpu());

    std::cout << "==========================================================" << std::endl;
    std::cout << "   Heads-Up Texas Hold'em DQN Reinforcement Learning" << std::endl;
    std::cout << "==========================================================" << std::endl;
    std::cout << "This agent learns betting strategies on a 52-card deck" << std::endl;
    std::cout << "using Monte Carlo rollouts for hand equity estimation." << std::endl;
    std::cout << "==========================================================" << std::endl;

    int numEpisodes = 15000;
    std::cout << "Enter training episodes (default 15000): ";
    std::string input;
    std::getline(std::cin, input);
    if (!input.empty()) {
        std::stringstream ss(input);
        ss >> numEpisodes;
    }

    PokerDQNAgent agent(11, 3, numEpisodes);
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
