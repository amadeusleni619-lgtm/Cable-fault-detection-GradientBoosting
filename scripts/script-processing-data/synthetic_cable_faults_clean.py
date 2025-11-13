# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 23:40:14 2025

@author: Leni
"""

import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np

# Dossier principal et création du dossier plots
data_folder = "C:/Users/Leni/Desktop/données"
plot_folder = os.path.join(data_folder, "plots")
os.makedirs(plot_folder, exist_ok=True)

# Chargement des données
df = pd.read_csv(os.path.join(data_folder, "synthetic_cable_faults_clean.csv"))

# ======================
# Histogramme de la distance réelle
# ======================
plt.figure(figsize=(8, 5))
if 'real_distance' in df.columns:
    sns.histplot(df['real_distance'], bins=50, kde=True)
    plt.title('Distribution de la distance réelle')
    plt.xlabel('Distance (m)')
    plt.ylabel('Fréquence')
    hist_file = os.path.join(plot_folder, "hist_real_distance.png")
    plt.savefig(hist_file)
    plt.close()
    print(f"✅ Histogramme sauvegardé : {hist_file}")
else:
    print("⚠️ Colonne 'real_distance' introuvable dans les données.")

# ======================
# Encodage automatique
# ======================
df_encoded = pd.get_dummies(df, drop_first=True)

# ======================
# Matrice de corrélation
# ======================
corr_matrix = df_encoded.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=False, cmap="coolwarm")
plt.title("Matrice de corrélation (avec variables encodées)")
corr_file = os.path.join(plot_folder, "correlation_matrix_encoded.png")
plt.savefig(corr_file)
plt.close()
print(f"✅ Matrice de corrélation sauvegardée : {corr_file}")

# ======================
# Top 10 corrélations fortes
# ======================

# Transformation de la matrice en liste (paires de colonnes)
corr_unstacked = corr_matrix.unstack()

# Suppression des corrélations avec soi-même
corr_unstacked = corr_unstacked[corr_unstacked.index.get_level_values(0) != corr_unstacked.index.get_level_values(1)]

# Suppression des doublons symétriques (A-B et B-A)
corr_unstacked = corr_unstacked.drop_duplicates()

# Tri par valeur absolue (pour obtenir les plus fortes corrélations)
corr_sorted = corr_unstacked.sort_values(key=np.abs, ascending=False)

# Sélection du top 10
top_10 = corr_sorted.head(10)

print("\n🔝 10 corrélations les plus fortes (positives ou négatives) :")
for (var1, var2), corr_value in top_10.items():
    print(f"  {var1} ↔ {var2} : {corr_value:.3f}")

# ======================
# Export CSV
# ======================
top_corr_df = pd.DataFrame(
    [(var1, var2, corr_value) for (var1, var2), corr_value in top_10.items()],
    columns=["Variable 1", "Variable 2", "Corrélation"]
)
top_corr_file = os.path.join(plot_folder, "top_10_correlations.csv")
top_corr_df.to_csv(top_corr_file, index=False, encoding='utf-8-sig')

print(f"\n💾 Fichier CSV sauvegardé : {top_corr_file}")
