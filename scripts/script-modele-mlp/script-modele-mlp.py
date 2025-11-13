# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 01:18:07 2025

@author: Leni
"""

import pandas as pd
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# --- Dossiers ---
data_folder = "C:/Users/Leni/Desktop/dons"
plot_folder = os.path.join(data_folder, "plots")
os.makedirs(plot_folder, exist_ok=True)

# --- Chargement des données ---
X_train = pd.read_csv(os.path.join(data_folder, "X_train.csv"))
X_test = pd.read_csv(os.path.join(data_folder, "X_test.csv"))
y_train = pd.read_csv(os.path.join(data_folder, "y_train.csv"))
y_test = pd.read_csv(os.path.join(data_folder, "y_test.csv"))

# --- tdr_distance est maintenant conservé ---
# (ne plus supprimer cette colonne)

# --- Détection automatique des colonnes ---
colonnes_categorique = [c for c in X_train.columns if (
    c.startswith("soil_type_") or c.startswith("shielding_blindage_") or c.startswith("defect_type_")
)]
colonnes_numerique = [c for c in X_train.columns if c not in colonnes_categorique]

# --- Vérification que test et train ont les mêmes colonnes ---
assert list(X_train.columns) == list(X_test.columns), "Train et Test doivent avoir les mêmes colonnes"

# --- Préparation des données ---
X_train_all = X_train.values
X_test_all = X_test.values

# --- Normalisation ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_all)
X_test_scaled = scaler.transform(X_test_all)

# --- Entraînement du MLP optimisé ---
mlp = MLPRegressor(
    hidden_layer_sizes=(64, 32, 16),  # réseau léger suffisant car tdr_distance est très informatif
    activation='relu',
    solver='adam',
    max_iter=2000,
    random_state=42
)
mlp.fit(X_train_scaled, y_train.values.ravel())

# --- Prédictions ---
y_pred = mlp.predict(X_test_scaled)
y_test_vect = y_test.values.ravel()

# --- Évaluation ---
mae = mean_absolute_error(y_test_vect, y_pred)
mse = mean_squared_error(y_test_vect, y_pred)
r2 = r2_score(y_test_vect, y_pred)
taux_reussite = r2 * 100

print(f"✅ MAE : {mae:.2f}, MSE : {mse:.2f}, R² : {r2:.2f} ({taux_reussite:.1f}% réussite)")

# --- Analyse d'importance des features ---
importance = permutation_importance(mlp, X_test_scaled, y_test_vect, n_repeats=10, random_state=42)
feat_importances = pd.Series(importance.importances_mean, index=X_train.columns).sort_values(ascending=False)
print("\n🔹 Importance des features :")
print(feat_importances)

# --- Sauvegarde du modèle ---
mlp_file = os.path.join(data_folder, "model_mlp.joblib")
joblib.dump(mlp, mlp_file)
print(f"✅ Modèle MLP sauvegardé : {mlp_file}")

# --- Sauvegarde des résultats ---
result_file = os.path.join(data_folder, "evaluation_results.txt")
with open(result_file, "w") as f:
    f.write(f"MAE: {mae:.2f}\n")
    f.write(f"MSE: {mse:.2f}\n")
    f.write(f"R²: {r2:.2f}\n")
    f.write(f"Taux de réussite: {taux_reussite:.1f}%\n")
    f.write("\nImportance des features:\n")
    f.write(str(feat_importances))
print(f"✅ Résultats sauvegardés : {result_file}")

# --- Visualisation Prédiction vs Réel ---
plt.figure(figsize=(8, 8))
plt.scatter(y_test_vect, y_pred, alpha=0.3)
plt.plot([0, max(y_test_vect)], [0, max(y_test_vect)], 'r--')
plt.xlabel("Distance réelle")
plt.ylabel("Distance prédite (MLP)")
plt.title("MLP : Prédiction vs Réel")
mlp_plot_file = os.path.join(plot_folder, "mlp_pred_vs_real.png")
plt.savefig(mlp_plot_file)
plt.close()
print(f"✅ Graphique sauvegardé : {mlp_plot_file}")
