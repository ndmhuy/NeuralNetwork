import csv
import math
import os

def main():
    input_csv = 'test_protein.csv'
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found in workspace root.")
        return

    print(f"Processing Protein CASP data from {input_csv}...")
    with open(input_csv, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    # Parse rows: RMSD,F1,F2,F3,F4,F5,F6,F7,F8,F9
    # Target is RMSD (index 0), features are F1-F9 (indices 1-9)
    samples = []
    for row in rows:
        if not row:
            continue
        try:
            label = float(row[0])
            feats = [float(val) for val in row[1:10]]
            samples.append({'features': feats, 'label': label})
        except ValueError:
            continue

    print(f"Loaded {len(samples)} protein instances.")

    # Split into 80% train, 20% test
    split_idx = int(len(samples) * 0.8)
    train_samples = samples[:split_idx]
    test_samples = samples[split_idx:]

    num_features = 9
    means = [0.0] * num_features
    stds = [0.0] * num_features

    # Compute means on training features
    for s in train_samples:
        for j in range(num_features):
            means[j] += s['features'][j]

    for j in range(num_features):
        means[j] /= len(train_samples)

    # Compute standard deviations on training features
    for s in train_samples:
        for j in range(num_features):
            stds[j] += (s['features'][j] - means[j]) ** 2

    for j in range(num_features):
        stds[j] = math.sqrt(stds[j] / len(train_samples))
        if stds[j] < 1e-8:
            stds[j] = 1.0

    # Normalize datasets
    def normalize(s):
        norm_feats = []
        for j in range(num_features):
            norm_feats.append((s['features'][j] - means[j]) / stds[j])
        return {'features': norm_feats, 'label': s['label']}

    train_normalized = [normalize(s) for s in train_samples]
    test_normalized = [normalize(s) for s in test_samples]

    # Save to data directory
    os.makedirs('data', exist_ok=True)
    write_csv('data/protein_train.csv', train_normalized)
    write_csv('data/protein_test.csv', test_normalized)
    print(f"Successfully generated train samples: {len(train_normalized)}, test samples: {len(test_normalized)}")

def write_csv(filename, samples_list):
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        for s in samples_list:
            row = s['features'] + [s['label']]
            writer.writerow(row)

if __name__ == '__main__':
    main()
