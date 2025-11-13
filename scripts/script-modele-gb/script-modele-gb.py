# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 01:33:09 2025

@author: Leni
"""

import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor

# --- Dossiers ---
data_folder = "C:/Users/Leni/Desktop/donss"
plot_folder = os.path.join(data_folder, "plots")
os.makedirs(plot_folder, exist_ok=True)

# --- Chargement des données ---
X_train = pd.read_csv(os.path.join(data_folder, "X_train.csv"))
X_test = pd.read_csv(os.path.join(data_folder, "X_test.csv"))
y_train = pd.read_csv(os.path.join(data_folder, "y_train.csv"))
y_test = pd.read_csv(os.path.join(data_folder, "y_test.csv"))

# --- tdr_distance conservé ---
# (ne plus supprimer cette colonne)

# --- Vérification que test et train ont les mêmes colonnes ---
assert list(X_train.columns) == list(X_test.columns), "Train et Test doivent avoir les mêmes colonnes"

# --- Préparation des données ---
X_train_all = X_train.values
X_test_all = X_test.values

# --- Normalisation (optionnelle pour GB mais OK) ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_all)
X_test_scaled = scaler.transform(X_test_all)

# --- Gradient Boosting Regressor ---
gb = GradientBoostingRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42
)
gb.fit(X_train_scaled, y_train.values.ravel())

# --- Prédictions ---
y_pred = gb.predict(X_test_scaled)
y_test_vect = y_test.values.ravel()

# --- Évaluation ---
mae = mean_absolute_error(y_test_vect, y_pred)
mse = mean_squared_error(y_test_vect, y_pred)
r2 = r2_score(y_test_vect, y_pred)
taux_reussite = r2 * 100

print(f"✅ MAE : {mae:.3f}, MSE : {mse:.3f}, R² : {r2:.4f} ({taux_reussite:.1f}% réussite)")

# --- Importance des features ---
feat_importances = pd.Series(gb.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\n🔹 Importance des features :")
print(feat_importances)

# --- Sauvegarde du modèle ---
gb_file = os.path.join(data_folder, "model_gb.joblib")
joblib.dump(gb, gb_file)
print(f"✅ Modèle Gradient Boosting sauvegardé : {gb_file}")

# --- Sauvegarde des résultats ---
result_file = os.path.join(data_folder, "evaluation_results.txt")
with open(result_file, "w") as f:
    f.write(f"MAE: {mae:.3f}\n")
    f.write(f"MSE: {mse:.3f}\n")
    f.write(f"R²: {r2:.4f}\n")
    f.write(f"Taux de réussite: {taux_reussite:.1f}%\n")
    f.write("\nImportance des features:\n")
    f.write(str(feat_importances))
print(f"✅ Résultats sauvegardés : {result_file}")

# --- Visualisation Prédiction vs Réel ---
plt.figure(figsize=(8, 8))
plt.scatter(y_test_vect, y_pred, alpha=0.3)
plt.plot([0, max(y_test_vect)], [0, max(y_test_vect)], 'r--')
plt.xlabel("Distance réelle")
plt.ylabel("Distance prédite (Gradient Boosting)")
plt.title("Gradient Boosting : Prédiction vs Réel")
gb_plot_file = os.path.join(plot_folder, "gb_pred_vs_real.png")
plt.savefig(gb_plot_file)
plt.close()
print(f"✅ Graphique sauvegardé : {gb_plot_file}")
