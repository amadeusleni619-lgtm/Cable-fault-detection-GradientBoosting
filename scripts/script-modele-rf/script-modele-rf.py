# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 21:51:45 2025

@author: Leni
"""

import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# --- Dossiers ---
data_folder = "C:/Users/Leni/Desktop/donr"
plot_folder = os.path.join(data_folder, "plots")
os.makedirs(plot_folder, exist_ok=True)

# --- Chargement des données ---
X_train = pd.read_csv(os.path.join(data_folder, "X_train.csv"))
X_test = pd.read_csv(os.path.join(data_folder, "X_test.csv"))
y_train = pd.read_csv(os.path.join(data_folder, "y_train.csv"))
y_test = pd.read_csv(os.path.join(data_folder, "y_test.csv"))

# --- Vérification que test et train ont les mêmes colonnes ---
assert list(X_train.columns) == list(X_test.columns), "Train et Test doivent avoir les mêmes colonnes"

# --- Préparation des données ---
X_train_all = X_train.values
X_test_all = X_test.values

# --- Normalisation (facultative pour Random Forest, mais on peut la garder pour cohérence) ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_all)
X_test_scaled = scaler.transform(X_test_all)

# --- Random Forest Regressor ---
rf = RandomForestRegressor(
    n_estimators=300,      # nombre d’arbres
    max_depth=12,          # profondeur maximale
    min_samples_split=4,   # division minimale
    min_samples_leaf=2,    # nombre min d’échantillons dans une feuille
    n_jobs=-1,             # parallélisation complète
    random_state=42
)
rf.fit(X_train_scaled, y_train.values.ravel())

# --- Prédictions ---
y_pred = rf.predict(X_test_scaled)
y_test_vect = y_test.values.ravel()

# --- Évaluation ---
mae = mean_absolute_error(y_test_vect, y_pred)
mse = mean_squared_error(y_test_vect, y_pred)
r2 = r2_score(y_test_vect, y_pred)
taux_reussite = r2 * 100

print(f"✅ MAE : {mae:.3f}, MSE : {mse:.3f}, R² : {r2:.4f} ({taux_reussite:.1f}% réussite)")

# --- Importance des features ---
feat_importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\n🔹 Importance des features :")
print(feat_importances)

# --- Sauvegarde du modèle ---
rf_file = os.path.join(data_folder, "model_rf.joblib")
joblib.dump(rf, rf_file)
print(f"✅ Modèle Random Forest sauvegardé : {rf_file}")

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
plt.ylabel("Distance prédite (Random Forest)")
plt.title("Random Forest : Prédiction vs Réel")
rf_plot_file = os.path.join(plot_folder, "rf_pred_vs_real.png")
plt.savefig(rf_plot_file)
plt.close()
print(f"✅ Graphique sauvegardé : {rf_plot_file}")
