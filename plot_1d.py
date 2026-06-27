import os
import csv
import matplotlib.pyplot as plt

def main():
    # Set paths
    losses_path = "build/losses_1d.csv"
    preds_path = "build/predictions_1d.csv"
    
    # Fallback to local directory if build/ doesn't exist
    if not os.path.exists(losses_path):
        losses_path = "losses_1d.csv"
    if not os.path.exists(preds_path):
        preds_path = "predictions_1d.csv"

    # Check if files exist
    if not os.path.exists(losses_path) or not os.path.exists(preds_path):
        print("Error: Could not find CSV output files. Please run the C++ executable first.")
        return

    # Load losses using standard csv module
    epochs = []
    train_losses = []
    val_losses = []
    with open(losses_path, mode='r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row['epoch']))
            train_losses.append(float(row['train_loss']))
            val_losses.append(float(row['val_loss']))

    # Load predictions using standard csv module
    xs = []
    true_ys = []
    pred_ys = []
    true_y_label = 'Target function'
    with open(preds_path, mode='r') as f:
        reader = csv.DictReader(f)
        # Find column name that starts with true_y
        true_y_col = next((col for col in reader.fieldnames if col.startswith('true_y')), 'true_y')
        if '(' in true_y_col and ')' in true_y_col:
            formula = true_y_col.split('(')[1].split(')')[0]
            true_y_label = f"Target: {formula}"
            
        for row in reader:
            xs.append(float(row['x']))
            true_ys.append(float(row[true_y_col]))
            pred_ys.append(float(row['pred_y']))

    # Setup plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 1. Plot Loss Curves (Training vs Validation)
    ax1.plot(epochs, train_losses, label='Train Loss (MSE)', color='#1f77b4', linewidth=2)
    ax1.plot(epochs, val_losses, label='Val Loss (MSE)', color='#ff7f0e', linestyle='--', linewidth=2)
    ax1.set_title('Learning Curves (Train vs Validation Loss)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(fontsize=11)
    
    # Use log scale if losses have high dynamic range
    if max(train_losses) / (min(train_losses) + 1e-8) > 50:
        ax1.set_yscale('log')
        ax1.set_ylabel('Loss (Log Scale)', fontsize=12)

    # 2. Plot Function Curve Fit
    ax2.plot(xs, true_ys, label=true_y_label, color='#2ca02c', linewidth=2.5)
    ax2.scatter(xs, pred_ys, label='Model Predictions', color='#d62728', marker='o', s=15, alpha=0.8)
    ax2.set_title('Model Generalization Fit', fontsize=14, fontweight='bold')
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel('y', fontsize=12)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(fontsize=11)

    # Tight layout and save
    plt.tight_layout()
    output_path = "plot_1d.png"
    plt.savefig(output_path, dpi=300)
    print(f"Saved visualization plot to: {os.path.abspath(output_path)}")
    plt.close()

if __name__ == '__main__':
    main()
