# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 23:58:25 2025

@author: Leni
"""

import pandas as pd
import os
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

# Dossier principal
data_folder = "C:/Users/Leni/Desktop/données"
os.makedirs(data_folder, exist_ok=True)

# Chargement du CSV
df = pd.read_csv(os.path.join(data_folder, "synthetic_cable_faults_clean.csv"))

# Variables catégorielles et numériques
categorical_cols = ['soil_type', 'shielding', 'defect_type']
numeric_cols = df.drop(columns=categorical_cols + ['real_distance']).columns

# Encodage des variables catégorielles
ohe = OneHotEncoder(sparse_output=False)
cat_encoded = ohe.fit_transform(df[categorical_cols])
cat_cols = ohe.get_feature_names_out(categorical_cols)
df_cat = pd.DataFrame(cat_encoded, columns=cat_cols)

# Normalisation des variables numériques
scaler = StandardScaler()
df_num_scaled = pd.DataFrame(scaler.fit_transform(df[numeric_cols]), columns=numeric_cols)

# Création du jeu de données final
X = pd.concat([df_num_scaled, df_cat], axis=1)
y = df['real_distance']

# Sauvegarde des outils
joblib.dump(ohe, os.path.join(data_folder, "encoder.joblib"))
joblib.dump(scaler, os.path.join(data_folder, "scaler.joblib"))

# Sauvegarde du dataset prétraité
X_file = os.path.join(data_folder, "X_preprocessed.csv")
X.to_csv(X_file, index=False)

y_file = os.path.join(data_folder, "y_preprocessed.csv")
y.to_csv(y_file, index=False)

print(f"✅ Prétraitement terminé et sauvegardé : {X_file}, {y_file}")
