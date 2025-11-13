🔌 Détection et Localisation Intelligente des Défauts dans les Câbles Souterrains à l’aide de l’IA

Auteur :Merveille Amadeus Leni 
Institution : Projet de recherche indépendant - Institut Erdos Euler avec appui futur envisagé de la SNEL  
Année : 2025


🧠 Objectif du projet

Ce projet vise à développer un modèle d’intelligence artificielle capable de localiser automatiquement les défauts dans les câbles souterrains en utilisant des données issues de la réflectométrie temporelle (TDR), des mesures électriques et des paramètres d’installation (sol, profondeur, courbure, humidité, etc.).
L’objectif à long terme est de réduire les temps d’interruption, d’améliorer la maintenance prédictive et de fournir un outil d’aide à la décision intelligent aux ingénieurs de la SNEL et d’autres opérateurs de réseaux électriques.


🧩 Structure du projet

📁 cable-fault-detection-GB
│   📁 data
│   │   📁 processed
│   │   │   📄 X_preprocessed.csv
│   │   │   📄 X_test.csv
│   │   │   📄 X_train.csv
│   │   │   📄 y_preprocessed.csv
│   │   │   📄 y_test.csv
│   │   │   📄 y_train.csv
│   │   📁 synthetic
│   │   │   📄 synthetic_cable_faults_clean.csv
│   │   │   📄 synthetic_cable_faults_full.csv
│   📁 LICENSE
│   │   📄 LICENSE.txt
│   📁 models
│   │   📁 model-gb
│   │   │   📄 model_gb.joblib
│   │   📁 model-mlp
│   │   │   📄 model_mlp.joblib
│   │   📁 model-rf
│   │   │   📄 model_rf.joblib
│   📁 plots
│   │   📁 plots-gb
│   │   │   📄 gb_pred_vs_real.png
│   │   📁 plots-mlp
│   │   │   📄 mlp_pred_vs_real.png
│   │   📁 plots-processed
│   │   │   📄 correlation_matrix_encoded.png
│   │   │   📄 hist_real_distance.png
│   │   📁 plots-rf
│   │   │   📄 rf_pred_vs_real.png
│   📁 README.md
│   📁 requirements.txt
│   │   📄 requirements.txt
│   📁 scripts
│   │   📁 script-modele-gb
│   │   │   📄 script-modele-gb.py
│   │   📁 script-modele-mlp
│   │   │   📄 script-modele-mlp.py
│   │   📁 script-modele-rf
│   │   │   📄 script-modele-rf.py
│   │   📁 script-processing-data
│   │   │   📄 script-processing1.py
│   │   │   📄 script-processing2.py
│   │   │   📄 synthetic_cable_faults_clean.py
│   │   📁 script-synthetic-data
│   │   │   📄 script-data-synthetic.py


⚙️ Installation et exécution

1. Cloner le dépôt
```bash
git clone https://github.com/amadeusleni619-lgtm/cable-fault-detection-GradientBoosting.git
cd cable-fault-detection-MLP
2️. Installer les dépendances
pip install -r requirements.txt
3️. Générer les données synthétiques
4️. Prétraiter les données
5️. Entraîner le modèle
6️. Évaluer le modèle

 
📊 Données utilisées
Les données sont simulées à partir de conditions réalistes :
•	Type de sol : argile, sable, roche, terre organique
•	Profondeur d’installation, diamètre, courbure, nombre de raccords
•	Mesures électriques : tension RMS, courant RMS, harmoniques, fréquence
•	Données TDR : distance mesurée et distance réelle
•	Facteurs environnementaux : humidité, température, âge du câble
L’ensemble permet de générer un jeu de 8 000 à 20 000 échantillons pour l’entraînement.
 
🤖 Modèle IA
Le modèle principal est un réseau de neurones multicouche (MLP) entraîné sur les données traitées.
L’objectif est de prédire la distance réelle du défaut à partir des mesures TDR et autres paramètres.
Sortie :
•	real_distance = distance estimée du défaut (mètres)
 
🧪 Évaluation
Les performances du modèle sont évaluées en utilisant :
•	Erreur quadratique moyenne (RMSE)
•	Erreur absolue moyenne (MAE)
•	Score R²
•	Visualisations des écarts de prédiction
Les résultats et graphiques sont enregistrés automatiquement dans le dossier /results et /plots.
 
🔬 Travaux futurs
Le projet prévoit un partenariat avec la SNEL pour :
•	Accéder à des données réelles de défauts sur le réseau de Kinshasa
•	Réentraîner (fine-tuning) du modèle sur des données réelles
•	Développer une version intégrée dans un système de supervision (SCADA)
 
📚 Références
Les principales études ayant inspiré ce projet sont citées dans l’article associé :
•	Rahman et al. (2023). AI-Based Fault Detection in Underground Power Cables Using TDR and Neural Networks. IEEE Transactions on Power Delivery.
•	Chen et al. (2021). Deep Learning Models for Partial Discharge Detection in XLPE Cables. Electric Power Systems Research.
•	Saini & Bansal (2022). Wavelet-TDR Fusion and Machine Learning for Cable Fault Localization. SpringerLink.
 
📄 Licence
Ce projet est distribué sous licence MIT.
 
👤 Auteur
Merveille Amadeus Leni
📍 Kinshasa, République Démocratique du Congo
📧 Contact : amadeusleni619@gmail.com 
🔗 Profil GitHub
 
Contribuer
Les suggestions, améliorations de code et collaborations de recherche sont les bienvenues.
Vous pouvez ouvrir une issue ou proposer une pull request sur ce dépôt.
 
"Vers une maintenance prédictive et intelligente des réseaux électriques africains."
 
README mis à jour : Novembre 2025
 
