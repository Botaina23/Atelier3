# Atelier 3 – Deep Learning : modèles séquentiels avec PyTorch
 
**Université Abdelmalek Essaadi – Faculté des Sciences et Techniques de Tanger**
**Département Génie Informatique – Master SITBD – Deep Learning – Pr. ELAACHAK Lotfi**
**Réalisé par :**Botaina Ahadri**
 
---
 
## 1. Objectif
Se familiariser avec PyTorch et construire des architectures de réseaux de neurones profonds pour le traitement du langage naturel (NLP) avec des modèles séquentiels :
- **Partie 1** : scoring de la pertinence de textes arabes avec RNN, BiRNN, GRU et LSTM.
- **Partie 2** : fine-tuning de GPT-2 et génération de texte.
## 2. Structure du dépôt
| Fichier | Description |
|---|---|
| `Atelier3p1.ipynb` | Partie 1 : collecte, prétraitement, modèles, évaluation |
| `Atelier3p2.ipynb` | Partie 2 : fine-tuning GPT-2, génération, BLEU |
| `arabic_dataset.csv` | Dataset collecté (colonnes `text`, `score`) |
| `tuning_log.csv` | Résultats du grid search |
| `results_part1.csv` | Métriques finales sur le jeu de test |
 
## 3. Outils
Python, PyTorch, BeautifulSoup, NLTK, scikit-learn, Hugging Face Transformers, Google Colab (GPU), GitHub.
 
---
 
## 4. Partie 1 : Scoring de textes arabes
 
### 4.1 Collecte des données
- Thème : **l'intelligence artificielle** (mots-clés arabes : الذكاء الاصطناعي، تعلم الآلة، التعلم العميق…).
- Sources : flux RSS de Hespress, BBC Arabic, RT Arabic et Sky News Arabia (Independent Arabia a renvoyé une erreur 403 et a été ignoré), puis extraction du texte de chaque article avec `requests` et `BeautifulSoup`.
- Résultat : **124 articles** collectés après suppression des doublons, **111** après filtrage des textes trop courts.
### 4.2 Construction du score de pertinence
Chaque texte reçoit un score entre 0 et 10, calculé automatiquement :
1. Prétraitement (normalisation, stop-words, racinisation) du texte et des mots-clés du thème.
2. Similarité cosinus TF-IDF entre chaque texte et les mots-clés.
3. Conversion en **rang de pertinence relatif au corpus**, mis à l'échelle de 0 à 10 par pas de 0,5.
Distribution finale des scores : moyenne 5,05, écart-type 2,90, min 0, max 10. Classes obtenues après discrétisation : faible (< 4) = 47, moyen (4 à 7) = 33, élevé (> 7) = 31.
 
| Text | Score |
|---|---|
| أصدر الرئيس المنتدب للمجلس الأعلى للسلطة القضائية، الاثنين 30 نونبر 2026، دورية تحت عدد 26/49، تتعلق بتأطير استعمال أنظمة الذكاء الاصطناعي في المجال ... | 10.0 |
| قال محمد المهدي بنسعيد، وزير الشباب والثقافة والرياضة، إن التحولات الرقمية المتسارعة، وما يصاحبها من تطور في تقنيات الذكاء الاصطناعي والبيانات الضخمة ... | 9.0 |
 
**Première version du score :** le score était d'abord normalisé par la valeur maximale (un seul article à 10). Résultat : 106 textes sur 111 en classe « faible ». Les 4 modèles prédisaient alors tous la classe majoritaire, avec une accuracy de **0,882** et un F1-macro de **0,469** identiques, ce qui est trompeur. Le score a donc été remplacé par un rang de pertinence, qui équilibre les classes.
 
### 4.3 Pipeline de prétraitement NLP
1. Suppression des diacritiques et du tatweel.
2. Normalisation des lettres (إ أ آ → ا, ى → ي, ة → ه).
3. Suppression des caractères non arabes, chiffres et ponctuation.
4. Tokenisation.
5. Suppression des stop-words (NLTK, arabe).
6. Racinisation avec le stemmer ISRI.
7. Discrétisation du score en 3 classes.
8. Découpage : 70 % entraînement, 15 % validation, 15 % test. Vocabulaire construit sur l'entraînement seulement.
### 4.4 Modèles
Architecture : `Embedding → couche récurrente → Dropout → couche linéaire` (régression du score). Entraînement : perte MSE, optimiseur Adam, gradient clipping, early stopping sur la validation.
 
| Modèle | Couche récurrente |
|---|---|
| RNN | `nn.RNN` |
| BiRNN | `nn.RNN` bidirectionnel |
| GRU | `nn.GRU` |
| LSTM | `nn.LSTM` |
 
### 4.5 Réglage des hyper-paramètres
Grid search sur : learning rate {1e-3, 3e-3}, taille cachée {64, 128}, nombre de couches {1, 2}, dropout {0.2, 0.4}. Meilleures configurations (critère : MSE de validation) :
 
| Modèle | lr | hid | couches | dropout | val MSE |
|---|---|---|---|---|---|
| RNN | 0.003 | 128 | 1 | 0.2 | 1.917 |
| BiRNN | 0.001 | 128 | 2 | 0.4 | 1.852 |
| GRU | 0.001 | 128 | 2 | 0.4 | 1.939 |
| LSTM | 0.003 | 64 | 2 | 0.2 | 1.997 |
 
> Ces valeurs viennent de la première exécution du tuning. [Remplacez-les par celles du dernier tuning (`tuning_log.csv`) si elles diffèrent.]
 
### 4.6 Résultats sur le jeu de test
Une baseline (prédire toujours la moyenne du jeu d'entraînement) est ajoutée pour juger si les modèles apprennent réellement.
 
| Modèle | MAE | RMSE | R² | Accuracy (3 classes) | F1-macro |
|---|---|---|---|---|---|
| Baseline (moyenne) | 2.763 | 3.258 | -0.098 | 0.353 | 0.174 |
| RNN | 2.687 | 3.144 | -0.022 | 0.353 | 0.174 |
| BiRNN | 3.116 | 3.691 | -0.409 | 0.235 | 0.173 |
| GRU | 2.602 | 3.085 | 0.016 | 0.412 | 0.265 |
| LSTM | 2.742 | 3.175 | -0.043 | 0.353 | 0.174 |
 
**Analyse :**
- Le **GRU** obtient les meilleures valeurs sur toutes les métriques (MAE 2.602, RMSE 3.085, accuracy 0.412, F1 0.265). Les autres modèles sont au niveau de la baseline, et le BiRNN est en dessous.
- Aucun modèle n'a un R² nettement positif : les modèles n'ont pas appris de relation fiable entre le texte et le score.
- Le corpus est petit : 111 textes, soit environ 77 pour l'entraînement et 17 pour le test. Un seul texte change l'accuracy de près de 6 points, donc les écarts entre modèles (ex. 0.353 contre 0.412) ne sont pas statistiquement significatifs.
- Le score est calculé par similarité TF-IDF : c'est une fonction indirecte des fréquences de mots, difficile à retrouver pour un réseau récurrent avec si peu de données.
- Les articles sont longs : un RNN simple perd l'information du début de la séquence. Les portes du GRU et du LSTM gèrent mieux les dépendances longues, ce qui est cohérent avec le meilleur résultat du GRU.
- Le BiRNN, avec plus de paramètres, est plus exposé au surapprentissage sur un petit corpus.
**Remarque sur BLEU :** BLEU mesure la qualité d'un texte généré par rapport à une référence. Il n'est pas adapté à une régression ou une classification. Il est donc utilisé dans la Partie 2.
 
**Perspectives :** corpus plus grand (300 textes ou plus), découpage des articles en paragraphes, pooling sur toute la séquence, embeddings pré-entraînés pour l'arabe, annotation manuelle d'une partie des scores.
 
---
 
## 5. Partie 2 : Génération de texte avec GPT-2
 
### 5.1 Modèle
GPT-2 pré-entraîné (`gpt2`, 124M paramètres), classe `GPT2LMHeadModel` de la bibliothèque `transformers` (successeur de `pytorch-transformers`).
 
### 5.2 Dataset personnalisé
[Décrivez votre corpus : thème, nombre de paragraphes, langue, source (écrit à la main, généré, issu du scraping).]
 
### 5.3 Fine-tuning
Hyper-paramètres : 5 epochs, learning rate 5e-5, optimiseur AdamW (weight decay 0.01), scheduler linéaire avec warm-up de 10 %, batch size 2, longueur maximale 128 tokens.
 
| Epoch | Train loss | Val loss | Val perplexité |
|---|---|---|---|
| Avant fine-tuning | – | 3.779 | 43.8 |
| 1 | 4.025 | 3.602 | 36.7 |
| 2 | 3.139 | 3.493 | 32.9 |
| 3 | 2.518 | 3.483 | 32.6 |
| 4 | 2.086 | 3.515 | 33.6 |
| 5 | 2.184 | 3.532 | 34.2 |
 
**Analyse :**
- Le fine-tuning réduit la perplexité de validation de 43.8 à 34.2 (minimum 32.6 à l'epoch 3) : le modèle s'adapte au vocabulaire et au style du corpus.
- À partir de l'epoch 3, la loss d'entraînement continue de baisser (2.518 → 2.184) alors que la loss de validation remonte (3.483 → 3.532) : c'est du **surapprentissage**, dû à la très petite taille du corpus. Un arrêt à l'epoch 3 (early stopping) serait préférable.
- La validation repose sur très peu de textes : ces valeurs restent indicatives.
### 5.4 Génération
Phrase de départ : *"Artificial intelligence is"*
 
Texte généré :
> Artificial intelligence is a powerful machine learning system, which learns to recognize images and generate models. It can learn about many … [collez le paragraphe complet]
 
Paramètres : temperature = 0.8, top_k = 50, top_p = 0.95, repetition_penalty = 1.2.
 
Le texte est cohérent et dans le thème. La mention parasite « (Photo by Kevin Dietsch/Getty Images) » vient des données web du pré-entraînement de GPT-2 : avec un corpus de fine-tuning très petit, le modèle conserve ses habitudes d'origine.
 
### 5.5 Évaluation (BLEU)
BLEU est calculé entre la suite générée (prompt retiré) et la suite du texte de validation, moyenné sur 5 générations : **0.013**.
 
- Ce score très faible est attendu en génération libre : plusieurs continuations sont valides, et BLEU ne mesure que le recouvrement de n-grammes avec une seule référence.
- Une première mesure, où le prompt était inclus dans le texte généré, donnait **0.852**. Elle était artificiellement gonflée, car le prompt recopiait une partie de la référence. Cette erreur de protocole montre l'importance de ne comparer que la partie générée.
- La perplexité de validation (43.8 → 34.2) et la lecture des textes générés sont ici des indicateurs plus pertinents.
**Perspectives :** corpus plus grand (100 paragraphes ou plus), early stopping, plusieurs textes de validation, modèle arabe (`aubmindlab/aragpt2-base`) pour générer de l'arabe.
 
---
 
## 6. Exécution
1. Ouvrir les notebooks dans Google Colab (GPU T4 conseillé).
2. Exécuter les cellules dans l'ordre (la première cellule installe les bibliothèques).
3. Partie 1 : la cellule de scraping génère `arabic_dataset.csv`. En cas de redémarrage de la session, le fichier doit être ré-uploadé ou régénéré.
4. Partie 2 : remplacer la liste `texts` par votre propre corpus.
## 7. Synthèse personnelle
Dans cet atelier, j'ai appris à :
- collecter des textes arabes par scraping (RSS, BeautifulSoup) et à construire un dataset annoté par un score de pertinence ;
- prétraiter l'arabe : normalisation, stop-words, racinisation, discrétisation ;
- implémenter en PyTorch et comparer les architectures RNN, BiRNN, GRU et LSTM, et régler leurs hyper-paramètres ;
- reconnaître les pièges d'évaluation : un dataset déséquilibré donne une accuracy de 0,882 trompeuse, et une baseline est indispensable pour savoir si un modèle apprend ;
- fine-tuner un modèle Transformer pré-entraîné (GPT-2), suivre la perplexité, détecter le surapprentissage et générer du texte ;
- vérifier mes métriques : un BLEU de 0,852 s'est révélé faux à cause du prompt inclus, et la valeur réelle est de 0,013.
**Difficultés rencontrées :** petite taille du corpus, déséquilibre des scores, session Colab réinitialisée (perte des variables et du CSV), erreur 403 sur un flux RSS.
 
**Conclusion :** les modèles à portes (GRU, LSTM) sont plus adaptés aux textes longs que le RNN simple, mais la qualité et la taille des données pèsent plus que le choix de l'architecture. Le transfer learning avec GPT-2 donne de bons résultats avec peu de données, à condition de surveiller le surapprentissage.
 
