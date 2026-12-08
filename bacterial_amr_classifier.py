import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

# Set random seed for reproducibility
np.random.seed(42)

# ---------------------------------------------------------
# 1. Generate Synthetic Bacterial AMR Dataset
# ---------------------------------------------------------
N_ISOLATES = 800
AMR_GENES = [
    "blaTEM_1", "blaCTX_M_15", "aac6_Ib_cr", "gyrA_83L", 
    "parC_80I", "tetA", "sul1", "dfrA17", "ermB", "vanA"
]

# Generate binary matrix of gene presence/absence
X_data = np.random.binomial(1, p=0.3, size=(N_ISOLATES, len(AMR_GENES)))
df_features = pd.DataFrame(X_data, columns=AMR_GENES)

# Target: Resistance to Beta-lactams (driven by blaTEM_1 and blaCTX_M_15)
beta_lactam_score = 3.5 * df_features['blaCTX_M_15'] + 2.0 * df_features['blaTEM_1'] + np.random.normal(0, 1, N_ISOLATES)
y_beta_lactam = (beta_lactam_score > 1.5).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    df_features, y_beta_lactam, test_size=0.25, random_state=42, stratify=y_beta_lactam
)

# ---------------------------------------------------------
# 2. Train Random Forest AMR Classifier
# ---------------------------------------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_probs = rf_model.predict_proba(X_test)[:, 1]
auc_score = roc_auc_score(y_test, y_probs)

print(f"✔ Bacterial AMR Machine Learning Model Trained!")
print(f"   Beta-Lactam Resistance Test ROC-AUC: {auc_score:.4f}")

# ---------------------------------------------------------
# 3. Feature Importance (Resistance Determinants)
# ---------------------------------------------------------
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
sorted_genes = [AMR_GENES[i] for i in indices]

# ---------------------------------------------------------
# 4. Generate Visualization
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_probs)
ax1.plot(fpr, tpr, color='forestgreen', lw=2.5, label=f'Random Forest (AUC = {auc_score:.3f})')
ax1.plot([0, 1], [0, 1], color='gray', linestyle='--')
ax1.set_xlabel('False Positive Rate')
ax1.set_ylabel('True Positive Rate')
ax1.set_title('Bacterial AMR Prediction Performance', fontsize=12, fontweight='bold')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)

# Plot Feature Importances
ax2.barh(sorted_genes[::-1], importances[indices][::-1], color='teal')
ax2.set_xlabel('Gini Importance Score')
ax2.set_title('Top Resistance Gene Determinants', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("amr_model_evaluation.png", dpi=300)
print("✔ Plot saved as 'amr_model_evaluation.png'")
