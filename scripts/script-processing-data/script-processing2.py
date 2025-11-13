# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 00:08:45 2025

@author: Leni
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Dossier
data_folder = "C:/Users/Leni/Desktop/données"

# Chargement
X = pd.read_csv(os.path.join(data_folder, "X_preprocessed.csv"))
y = pd.read_csv(os.path.join(data_folder, "y_preprocessed.csv"))

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Sauvegarde
X_train_file = os.path.join(data_folder, "X_train.csv")
X_test_file = os.path.join(data_folder, "X_test.csv")
y_train_file = os.path.join(data_folder, "y_train.csv")
y_test_file = os.path.join(data_folder, "y_test.csv")

X_train.to_csv(X_train_file, index=False)
X_test.to_csv(X_test_file, index=False)
y_train.to_csv(y_train_file, index=False)
y_test.to_csv(y_test_file, index=False)

print(f"✅ Splits sauvegardés : {X_train_file}, {X_test_file}, {y_train_file}, {y_test_file}")
