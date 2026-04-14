import matplotlib.pyplot as plt
import os


def plot_metrics(metrics_dict, save_path="outputs/reports"):

    os.makedirs(save_path, exist_ok=True)

    names = list(metrics_dict.keys())
    values = list(metrics_dict.values())

    plt.figure()
    plt.bar(names, values)
    plt.title("GAN Evaluation Metrics")

    plt.savefig(f"{save_path}/metrics_plot.png")
    plt.close()


def plot_loss_curves(log_csv_path, save_path="outputs/plots"):
    import pandas as pd

    os.makedirs(save_path, exist_ok=True)

    df = pd.read_csv(log_csv_path)

    plt.figure(figsize=(8,4))
    plt.plot(df["epoch"], df["g_loss"], label="Generator")
    plt.plot(df["epoch"], df["d_loss"], label="Discriminator")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("GAN Loss Curves")
    plt.legend()

    plt.savefig(f"{save_path}/gan_loss.png")
    plt.close()


def plot_accuracy_comparison(base_acc, aug_acc, save_path="outputs/plots"):

    os.makedirs(save_path, exist_ok=True)

    plt.figure()
    plt.bar(["Baseline", "Augmented"], [base_acc, aug_acc])
    plt.title("Classifier Accuracy Comparison")

    plt.savefig(f"{save_path}/accuracy_comparison.png")
    plt.close()