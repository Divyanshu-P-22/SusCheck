from pathlib import Path
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "serif"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

plots_dir = Path("plots")
plots_dir.mkdir(exist_ok=True)

# 1. Model Performance & False Positive Rate (Test n=912)
models = ["SVM\n(Linear)", "SVM\n(RBF)", "Random\nForest"]
accuracy = [0.9156, 0.9419, 0.9923]
macro_f1 = [0.9150, 0.9416, 0.9923]
fpr = [0.0863, 0.0743, 0.0060]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=300, gridspec_kw={"width_ratios": [1.45, 1]})
x = np.arange(len(models))
width = 0.34

rects1 = ax1.bar(x - width / 2, accuracy, width, label="Accuracy", color="#1F4E79", edgecolor="black", linewidth=0.6)
rects2 = ax1.bar(x + width / 2, macro_f1, width, label="Macro-F1", color="#4A90E2", edgecolor="black", linewidth=0.6)
ax1.set_ylim(0.82, 1.03)
ax1.set_ylabel("Score", fontsize=10, fontweight="bold")
ax1.set_title("Accuracy & Macro-F1 (Test n=912)", fontsize=11, fontweight="bold", pad=10)
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=9, fontweight="bold")
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

for rect in rects1 + rects2:
    h = rect.get_height()
    ax1.annotate(
        f"{h:.4f}",
        xy=(rect.get_x() + rect.get_width() / 2, h),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
    )

bars_fpr = ax2.bar(
    models, fpr, width=0.44, color=["#C0392B", "#E67E22", "#1E8449"], edgecolor="black", linewidth=0.6
)
ax2.set_ylim(0, 0.11)
ax2.set_ylabel("False Positive Rate (FPR)", fontsize=10, fontweight="bold")
ax2.set_title("False Positive Rate (Lower is Better)", fontsize=11, fontweight="bold", pad=10)
ax2.set_xticks(x)
ax2.set_xticklabels(models, fontsize=9, fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.4)

for bar in bars_fpr:
    h = bar.get_height()
    ax2.annotate(
        f"{h:.4f}",
        xy=(bar.get_x() + bar.get_width() / 2, h),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
    )

plt.suptitle("Held-Out Test Evaluation Across Tuned Classifiers (ClaMP_Raw-5184, Deduplicated)", fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(plots_dir / "01_model_performance_fpr.png", dpi=300, bbox_inches="tight")
plt.close()

# 2. Top-10 Feature Overlap (6/10 Shared, Jaccard = 0.43)
shared_features = ["Characteristics", "DllCharacteristics", "ImageBase", "MajorSubsystemVersion", "Subsystem", "e_lfanew"]
svm_only_top10 = ["SizeOfOptionalHeader", "MajorOperatingSystemVersion", "SizeOfCode", "NumberOfSections"]
rf_only_top10 = ["AddressOfEntryPoint", "SizeOfInitializedData", "CheckSum", "SizeOfImage"]

fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 5.4)
ax.axis("off")
ax.text(5.25, 5.05, "Top-10 Feature Attribution Overlap: SVM (RBF Permutation) vs. Random Forest (TreeSHAP)", ha="center", va="center", fontsize=11.5, fontweight="bold")
ax.text(5.25, 4.72, "Shared Features: 6 / 10 (Jaccard Similarity = 0.43) | Active Feature Pool: 51 Features", ha="center", va="center", fontsize=9.5, style="italic", color="#444444")

def draw_card(x, y, w, h, title, items, hdr_col, body_col, bdr_col):
    ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", facecolor=body_col, edgecolor=bdr_col, linewidth=1.3))
    ax.add_patch(patches.FancyBboxPatch((x, y + h - 0.55), w, 0.55, boxstyle="round,pad=0.05,rounding_size=0.12", facecolor=hdr_col, edgecolor=bdr_col, linewidth=1.3))
    ax.text(x + w / 2, y + h - 0.275, title, ha="center", va="center", fontsize=9, fontweight="bold", color="white")
    start_y = y + h - 0.9
    step = (h - 0.85) / max(len(items), 1)
    for idx, item in enumerate(items):
        ax.text(x + w / 2, start_y - idx * step, f"• {item}", ha="center", va="center", fontsize=8.8)

draw_card(0.3, 0.5, 2.8, 3.85, "SVM Top-10 Only (4)", svm_only_top10, "#2C3E50", "#F4F6F9", "#2C3E50")
draw_card(3.65, 0.5, 3.2, 3.85, "Shared Top-10 Features (6)", shared_features, "#1E8449", "#EAFAF1", "#1E8449")
draw_card(7.4, 0.5, 2.8, 3.85, "RF Top-10 Only (4)", rf_only_top10, "#1F4E79", "#EBF5FB", "#1F4E79")
plt.tight_layout()
plt.savefig(plots_dir / "02_top10_feature_overlap.png", dpi=300, bbox_inches="tight")
plt.close()

# 3. Sample 0 Local Attribution (True Label = 0 Benign)
sample_feats = ["Characteristics", "ImageBase"]
svm_kernel_vals = [-0.3741, -0.1456]
rf_tree_vals = [-0.1523, -0.1761]

fig, ax = plt.subplots(figsize=(9.2, 4.2), dpi=300)
y_pos = np.arange(len(sample_feats))
bar_h = 0.34

b1 = ax.barh(y_pos + bar_h / 2, svm_kernel_vals, height=bar_h, label="SVM (RBF) KernelSHAP (0.6560 s)", color="#D35400", edgecolor="black", linewidth=0.6)
b2 = ax.barh(y_pos - bar_h / 2, rf_tree_vals, height=bar_h, label="Random Forest TreeSHAP", color="#1F4E79", edgecolor="black", linewidth=0.6)
ax.axvline(0, color="#222222", linewidth=1.0)
ax.set_xlim(-0.46, 0.06)
ax.set_yticks(y_pos)
ax.set_yticklabels(sample_feats, fontsize=10, fontweight="bold")
ax.invert_yaxis()
ax.set_xlabel("SHAP Attribution Value (Negative Pushes Toward Benign Class = 0)", fontsize=9.5, fontweight="bold")
ax.set_title("Local Explanation on Held-Out Test Sample 0 (True Label = 0: Benign)", fontsize=11, fontweight="bold", pad=10)
ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.legend(loc="lower left", frameon=True, fontsize=8.5)

for bar, col in [(b1[0], "#A04000"), (b1[1], "#A04000"), (b2[0], "#154360"), (b2[1], "#154360")]:
    w = bar.get_width()
    ax.annotate(f"{w:+.4f}", xy=(w, bar.get_y() + bar.get_height() / 2), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5, fontweight="bold", color=col)

plt.tight_layout()
plt.savefig(plots_dir / "03_sample0_local_attribution.png", dpi=300, bbox_inches="tight")
plt.close()

# 4. 5-Fold Train-Only Rank Stability (Spearman's rho)
stab_models = ["SVM (RBF)\nPermutation Importance", "Random Forest\nTreeSHAP"]
rho_means = [0.6496, 0.9824]
rho_stds = [0.0282, 0.0057]

fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=300)
x_s = np.arange(len(stab_models))
bars_s = ax.bar(x_s, rho_means, yerr=rho_stds, capsize=8, width=0.42, color=["#E67E22", "#1F4E79"], edgecolor="black", linewidth=0.7, error_kw=dict(ecolor="#222222", lw=1.3))
ax.set_ylim(0.0, 1.12)
ax.set_ylabel("Mean Pairwise Spearman Rank Correlation (ρ)", fontsize=9.5, fontweight="bold")
ax.set_title("5-Fold Cross-Validation Rank Stability (Train Partition Only: n=3,648)", fontsize=11, fontweight="bold", pad=10)
ax.set_xticks(x_s)
ax.set_xticklabels(stab_models, fontsize=9.5, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.4)

for idx, bar in enumerate(bars_s):
    h, sd = bar.get_height(), rho_stds[idx]
    ax.annotate(f"ρ = {h:.4f}\n(± {sd:.4f})", xy=(bar.get_x() + bar.get_width() / 2, h + sd), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

plt.tight_layout()
plt.savefig(plots_dir / "04_five_fold_stability.png", dpi=300, bbox_inches="tight")
plt.close()

