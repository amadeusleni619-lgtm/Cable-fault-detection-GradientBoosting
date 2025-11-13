# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 13:43:06 2025

@author: Leni
"""

import numpy as np
import pandas as pd
import random
import os

# --- Paramètres ---
N = 20000
soil_types = ['argile', 'sable', 'roche', 'terre_organique']
defect_types = ['court_circuit', 'isolement_partiel', 'ouvert', 'terre']
shielding_types = ['blindage_present', 'blindage_absent']
installation_years = [1, 2, 5, 10, 15, 20, 25]  # âge du câble en années

# --- Dossier de sauvegarde ---
save_folder = "C:/Users/Leni/Desktop/données"  # <--- à adapter
os.makedirs(save_folder, exist_ok=True)
file_path = os.path.join(save_folder, "synthetic_cable_faults_full.csv")

# --- Génération des données ---
data = []

for _ in range(N):
    # Données de base du câble
    cable_length = random.uniform(200, 3000)
    soil_type = random.choice(soil_types)
    humidity = random.uniform(5, 95)
    temperature = random.uniform(5, 50)
    shielding = random.choice(shielding_types)
    age = random.choice(installation_years)
    depth = random.uniform(0.5, 3.0)
    diameter = random.uniform(20, 80)
    path_tortuosity = random.uniform(1.0, 1.7)
    curvature_factor = random.uniform(0, 0.2)
    joints = random.randint(0, 5)
    joint_resistance = joints * random.uniform(0.01, 0.05)

    # Données de défaut
    defect_type = random.choice(defect_types)
    defect_severity = random.uniform(0.2, 1.0)
    fault_resistance = random.uniform(0.1, 100)

    # Signaux électriques avant le défaut
    voltage_rms = random.uniform(900, 1100)
    current_rms = random.uniform(10, 150)
    freq = random.choice([50, 60])
    harmonic_3 = random.uniform(0, 0.05) * current_rms
    harmonic_5 = random.uniform(0, 0.03) * current_rms
    partial_discharge = random.uniform(0, 100)

    # Distance mesurée par TDR
    tdr_distance = random.uniform(0.05, 1.0) * cable_length

    # Calcul distance réelle
    soil_factor = {'argile': 0.03, 'sable': 0.02, 'roche': 0.01, 'terre_organique': 0.025}[soil_type]
    humidity_effect = (humidity - 50) / 10000
    temperature_effect = (temperature - 25) / 10000
    tortuosity_effect = (path_tortuosity - 1.0) * 0.015
    curvature_effect = curvature_factor * 0.02
    joints_effect = joints * 0.003
    age_effect = age / 1000
    defect_effect = defect_severity * 0.02

    total_error = (
        soil_factor + humidity_effect + temperature_effect +
        tortuosity_effect + curvature_effect + joints_effect +
        age_effect + defect_effect + np.random.normal(0, 0.005)
    )

    real_distance = tdr_distance * (1 - total_error)
    real_distance = max(0, min(real_distance, cable_length * path_tortuosity))

    data.append([
        cable_length, soil_type, humidity, temperature, shielding,
        age, depth, diameter, path_tortuosity, curvature_factor, joints,
        joint_resistance, defect_type, defect_severity, fault_resistance,
        voltage_rms, current_rms, freq, harmonic_3, harmonic_5, partial_discharge,
        tdr_distance, real_distance
    ])

# --- Création DataFrame ---
cols = [
    'cable_length', 'soil_type', 'humidity', 'temperature', 'shielding',
    'age', 'depth', 'diameter', 'path_tortuosity', 'curvature_factor', 'joints',
    'joint_resistance', 'defect_type', 'defect_severity', 'fault_resistance',
    'voltage_rms', 'current_rms', 'freq', 'harmonic_3', 'harmonic_5', 'partial_discharge',
    'tdr_distance', 'real_distance'
]

df = pd.DataFrame(data, columns=cols)

# --- Sauvegarde ---
df.to_csv(file_path, index=False)
print(f"✅ Jeu de données enrichi enregistré : {file_path}")
print(df.head(5))
