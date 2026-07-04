import csv
import math
import os

def stdev(arr):
    n = len(arr)
    if n <= 1:
        return 0.0
    mean = sum(arr) / n
    variance = sum((x - mean) ** 2 for x in arr) / (n - 1)
    return math.sqrt(variance)

def main():
    # Load CSV from the workspace root (downloaded test_spy.csv)
    input_csv = 'test_spy.csv'
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found in workspace root.")
        return

    print(f"Processing historical SPY data from {input_csv}...")
    with open(input_csv, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    # Parse rows: Date,Open,High,Low,Close,Volume,...
    data = []
    for row in rows:
        if not row:
            continue
        date = row[0]
        try:
            close = float(row[4])
            volume = float(row[5])
            data.append({'date': date, 'close': close, 'volume': volume})
        except ValueError:
            continue

    print(f"Loaded {len(data)} trading days.")

    # Compute daily log returns: r_t = ln(P_t / P_{t-1})
    log_rets = [0.0] * len(data)
    for t in range(1, len(data)):
        log_rets[t] = math.log(data[t]['close'] / data[t-1]['close'])

    num_features = 10
    samples = []

    # Start from index 50 to allow warm up of 50-day moving average.
    # End at len(data) - 5 to leave room for the 5-day future returns target
    for i in range(50, len(data) - 5):
        closes = [data[i-k]['close'] for k in range(50)]
        volumes = [data[i-k]['volume'] for k in range(20)]

        # Moving Averages (Simple)
        sma5 = sum(closes[:5]) / 5.0
        sma20 = sum(closes[:20]) / 20.0
        sma50 = sum(closes[:50]) / 50.0

        # Volatilities
        v5_rets = log_rets[i-4 : i+1]
        v20_rets = log_rets[i-19 : i+1]

        # Volume averages
        vsma5 = sum(volumes[:5]) / 5.0
        vsma20 = sum(volumes[:20]) / 20.0

        # 10 features
        feats = [
            math.log(data[i]['close'] / data[i-5]['close']),                  # x0: 5-day return
            math.log(data[i]['close'] / data[i-10]['close']),                 # x1: 10-day return
            math.log(data[i]['close'] / data[i-20]['close']),                 # x2: 20-day return
            (data[i]['close'] / sma5) - 1.0,                                  # x3: 5-day SMA ratio
            (data[i]['close'] / sma20) - 1.0,                                 # x4: 20-day SMA ratio
            (data[i]['close'] / sma50) - 1.0,                                 # x5: 50-day SMA ratio
            stdev(v5_rets),                                                   # x6: 5-day realized volatility
            stdev(v20_rets),                                                  # x7: 20-day realized volatility
            (vsma5 / vsma20) - 1.0 if vsma20 > 0.0 else 0.0,                  # x8: volume ratio
            log_rets[i]                                                       # x9: today's daily return
        ]

        # Label: next 5-day realized volatility (multiplied by 100 to scale targets nicely)
        future_rets = log_rets[i+1 : i+6]
        label = stdev(future_rets) * 100.0

        samples.append({'features': feats, 'label': label})

    # Divide: 80% train, 20% test chronologically
    split_idx = int(len(samples) * 0.8)
    train_samples = samples[:split_idx]
    test_samples = samples[split_idx:]

    # Calculate z-score means and standard deviations from training features only
    means = [0.0] * num_features
    stds = [0.0] * num_features

    for s in train_samples:
        for j in range(num_features):
            means[j] += s['features'][j]

    for j in range(num_features):
        means[j] /= len(train_samples)

    for s in train_samples:
        for j in range(num_features):
            stds[j] += (s['features'][j] - means[j]) ** 2

    for j in range(num_features):
        stds[j] = math.sqrt(stds[j] / len(train_samples))
        if stds[j] < 1e-8:
            stds[j] = 1.0

    # Normalize samples
    def normalize(s):
        norm_feats = []
        for j in range(num_features):
            norm_feats.append((s['features'][j] - means[j]) / stds[j])
        return {'features': norm_feats, 'label': s['label']}

    train_normalized = [normalize(s) for s in train_samples]
    test_normalized = [normalize(s) for s in test_samples]

    # Save to data directory
    os.makedirs('data', exist_ok=True)
    write_csv('data/quant_train.csv', train_normalized)
    write_csv('data/quant_test.csv', test_normalized)
    print(f"Successfully generated train samples: {len(train_normalized)}, test samples: {len(test_normalized)}")

def write_csv(filename, samples_list):
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        for s in samples_list:
            row = s['features'] + [s['label']]
            writer.writerow(row)

if __name__ == '__main__':
    main()
