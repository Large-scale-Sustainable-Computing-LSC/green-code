import matplotlib.pyplot as plt
import os
energy = [12.13, 14.65, 19.32, 24.01, 28.00, 32.55, 37.07, 45.85, 55.01, 64.01, 71.89]
codebleu = [0.3085, 0.3116, 0.3173, 0.3300, 0.3312, 0.3322, 0.3298, 0.3329, 0.3464, 0.3627, 0.3991]
labels = ["L3", "L5", "L7", "L9", "L11", "L13", "L15", "L19", "L23", "L27", "L31"]
plt.figure(figsize=(9, 6))
plt.plot(energy, codebleu, marker='o', linestyle='-', linewidth=2, markersize=8, color='#1f77b4')
for i, txt in enumerate(labels):
    offset = (0, 8) if i % 2 == 0 else (0, -15)
    plt.annotate(txt, (energy[i], codebleu[i]), textcoords="offset points", xytext=offset, ha='center', fontsize=10, fontweight='bold')
plt.title("OPT-2.7B Java Fixed-Exit Pareto Frontier", fontsize=14, pad=15)
plt.xlabel("Average Energy (mJ)", fontsize=12)
plt.ylabel("CodeBLEU Score", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.plot(energy[-1], codebleu[-1], marker='*', color='gold', markersize=15, markeredgecolor='black')
plt.tight_layout()
out_path = os.path.expanduser('~/greencode/results/figures/opt_java_metrics_comparison_ctx_0.2.pdf')
plt.savefig(out_path, dpi=300)
print(f"Plot saved successfully to: {out_path}")
