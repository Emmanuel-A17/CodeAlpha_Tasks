🚀 CodeAlpha — Projets du stage en Intelligence Artificielle

Bienvenue ! Ce dépôt présente les 4 projets réalisés pendant mon stage en Intelligence Artificielle chez CodeAlpha. Chaque projet est une application complète (code Python + interface web) avec son propre README détaillé.

Auteur : Emmanuel P.P BAKPE · GitHub : @Emmanuel-A17 · LinkedIn : www.linkedin.com/in/emmanuel-péniel-p-bakpe-084781447

📚 Les projets
#	Projet	Ce que ça fait	Technologies	Dossier / dépôt
1	🌍 Lingua — Outil de traduction	Traduit un texte entre ~80 langues, avec détection automatique de la langue	Python, Flask, HTML/CSS/JS, API de traduction	CodeAlpha_LanguageTranslator
2	💬 Chatbot FAQ	Répond aux questions fréquentes en comprenant la question (même mal écrite)	Python, Flask, NLTK, TF-IDF, similarité cosinus	CodeAlpha_FAQChatbot
3	🎵 Melodia — Musique générée par IA	Compose de nouvelles mélodies, à écouter et à télécharger (MIDI / WAV)	Python, PyTorch (LSTM), NumPy, Flask	CodeAlpha_MusicGenerator
4	🎯 Tracker — Détection et suivi d'objets	Détecte des objets dans une vidéo ou la webcam et leur donne un identifiant de suivi	Python, OpenCV, YOLOv4-tiny, SORT, Flask	CodeAlpha_ObjectDetectionTracking
🌍 1. Lingua — Outil de traduction
Choix de la langue source et de la langue cible parmi environ 80 langues.
Interface moderne avec fond animé ; le serveur Flask interroge un service de traduction en ligne (avec un service de secours).
Il faut une connexion internet pour traduire.
💬 2. Chatbot FAQ
Compare la question de l'utilisateur aux questions de la FAQ : nettoyage du texte, racinisation (NLTK), vecteurs TF-IDF, similarité cosinus.
Propose des questions proches quand il hésite, au lieu d'inventer une réponse.
Évalué sur des questions que je n'avais pas utilisées pour le régler : environ 89 % de bonnes réponses (sur une petite FAQ, donc à prendre comme un ordre de grandeur).
🎵 3. Melodia — Génération de musique
Pipeline complet : fichiers MIDI → séquence d'événements musicaux → réseau LSTM → nouvelle musique → fichiers MIDI et WAV.
Une chaîne de Markov sert de modèle de comparaison ; elle fonctionne même sans PyTorch.
Interface web avec « rouleau de piano » animé.
⚠️ Avec le petit jeu de données de démonstration, la musique reste simple. Pour un meilleur résultat, entraîner sur beaucoup de MIDI (ex. corpus de Bach).
🎯 4. Tracker — Détection et suivi d'objets
YOLOv4-tiny (via OpenCV) détecte 80 types d'objets ; SORT (filtre de Kalman + algorithme hongrois, codé en NumPy) leur donne un identifiant qui reste stable.
Utilisable avec la webcam ou un fichier vidéo, dans une fenêtre OpenCV ou dans le navigateur.
⚠️ Modèle léger : moins précis que les modèles récents, et les identifiants peuvent changer si deux objets se croisent.
▶️ Lancer un projet (Windows / VSCode)

Chaque projet se lance de la même façon. Exemple avec le chatbot :

powershell
cd CodeAlpha_FAQChatbot
pip install -r requirements.txt
python app.py

Ouvrir ensuite http://127.0.0.1:5000 dans le navigateur (et non en double-cliquant sur index.html). Un seul projet à la fois, car ils utilisent tous le port 5000.

Pour isoler les paquets, on peut d'abord créer un environnement virtuel :

powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\activate
Projet	Commandes spécifiques
Lingua	python app.py
Chatbot FAQ	python app.py
Melodia	python app.py (modèle de démonstration créé automatiquement) · python train.py pour entraîner le LSTM
Tracker	python app.py ou python track.py (fenêtre OpenCV)
🧰 Prérequis
Python 3.10 ou plus récent
Windows, macOS ou Linux, navigateur récent
Melodia (LSTM) : PyTorch (pip install torch, paquet volumineux)
Tracker : une webcam ou un fichier vidéo
⚠️ Remarque sur les limites

Ce sont des projets d'apprentissage. Ils fonctionnent, mais ne sont pas prévus pour un usage en production : petits jeux de données, modèles légers, serveur Flask de développement.

📬 Contact

Un retour, une question ou une idée d'amélioration ? Ouvrez une issue sur GitHub ou contactez-moi sur LinkedIn.

Projets réalisés dans le cadre du stage en Intelligence Artificielle de CodeAlpha.
