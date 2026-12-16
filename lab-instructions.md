# Build a Meeting Assistant with Whisper, LangChain, and Gradio

Ce guide suit les étapes du lab pour construire et exécuter l’application **en local sur ton PC**. Les scripts Python sont regroupés dans `src`. Lance les commandes depuis `lab2` avec `python -m src.<module>`. Le découpage pédagogique du lab et les sections des scripts sont conservés.

L’application traite un enregistrement déjà enregistré : **audio → transcription → correction du texte → compte rendu de réunion**. Elle ne capture pas une réunion en direct.

## Sommaire

- [Préparer l’environnement local](#préparer-lenvironnement-local)
- [Étape 1 : transcrire un fichier audio](#étape-1--transcrire-un-fichier-audio)
- [Découvrir Gradio](#découvrir-gradio)
- [Étape 2 : créer l’interface de transcription](#étape-2--créer-linterface-de-transcription)
- [Étape 3 : connecter IBM watsonx](#étape-3--connecter-ibm-watsonx)
- [Étape 4 : nettoyer et corriger la transcription](#étape-4--nettoyer-et-corriger-la-transcription)
- [Étape 5 : construire le prompt et la chaîne](#étape-5--construire-le-prompt-et-la-chaîne)
- [Étape 6 : lancer l’assistant complet](#étape-6--lancer-lassistant-complet)
- [Exercices](#exercices)
- [Résoudre les problèmes courants](#résoudre-les-problèmes-courants)
- [Vérification](#vérification)

## Préparer l’environnement local

Utilise **Python 3.10 à 3.12**. Ouvre un terminal dans le dossier `lab2` : toutes les commandes ci-dessous partent de ce dossier. Vérifie la version installée :

```bash
python3 --version
```

Sur macOS ou Linux, crée puis active un environnement virtuel :

```bash
python3 -m venv my_env
source my_env/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Si `python3` pointe vers une autre version, utilise explicitement `python3.12` pour créer l’environnement. Ensuite, `python` utilise l’interpréteur de l’environnement activé.

Sur Windows, utilise PowerShell :

```powershell
py -3.12 -m venv my_env
.\my_env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Si PowerShell bloque l’activation, tu peux utiliser directement `my_env\Scripts\python.exe` à la place de `python`.

Sur Debian/Ubuntu, si la création de l’environnement échoue avec `ensurepip is not available`, installe le paquet `python3-venv` correspondant à ton Python, puis recrée l’environnement. Une autre solution est :

```bash
python3 -m pip install --user virtualenv
python3 -m virtualenv my_env
source my_env/bin/activate
python -m pip install -r requirements.txt
```

Le fichier `requirements.txt` contient les versions compatibles utilisées par ce projet. FFmpeg sert à décoder l’audio : le code utilise l’installation système si disponible, sinon le binaire fourni par `imageio-ffmpeg`.

Enregistre les modifications de code avant de relancer un script. Garde le terminal du serveur ouvert. Pour arrêter une application, appuie sur **Ctrl+C**, attends le retour du prompt, puis lance la suivante.

## Étape 1 : transcrire un fichier audio

**Fichier :** [simple_speech2text.py](src/simple_speech2text.py).

Ce script télécharge l’enregistrement d’exemple puis utilise le modèle anglais `openai/whisper-tiny.en`. Commence par télécharger seulement le fichier :

```bash
python -m src.simple_speech2text --download-only
```

Le fichier `sample-meeting.wav` apparaît dans `lab2`. Il dure environ **56 secondes**. Tu peux l’écouter avec le lecteur audio de ton ordinateur ; aucun téléchargement depuis un explorateur d’IDE distant n’est nécessaire.

Pour le transcrire dans le terminal :

```bash
python -m src.simple_speech2text
```

Au premier appel, Transformers télécharge les fichiers du modèle Whisper. Le chargement peut prendre du temps. Les appels suivants réutilisent les fichiers téléchargés.

Le cœur de la transcription est partagé dans [audio_utils.py](src/audio_utils.py) :

```python
# Convert the uploaded recording into transcript text.
text = transcribe_audio(
    str(sample),
    model_id="openai/whisper-tiny.en",
)
print(text)
```

`transcribe_audio()` valide le fichier, prépare FFmpeg, charge le pipeline Whisper en cache et récupère le champ `text` du résultat. Transformers traite l’audio en segments de 30 secondes ; PyTorch exécute le modèle sur CUDA si disponible, sinon sur CPU.

## Découvrir Gradio

**Fichier :** [hello.py](src/hello.py).

```bash
python -m src.hello
```

Ouvre [http://127.0.0.1:5000](http://127.0.0.1:5000) dans ton navigateur. Saisis un prénom puis sélectionne **Submit**. Cet exemple explique comment Gradio relie une entrée, une fonction Python et une sortie.

Arrête `src/hello.py` avec **Ctrl+C** avant de lancer l’application de transcription sur le même port.

## Étape 2 : créer l’interface de transcription

**Fichier :** [speech2text_app.py](src/speech2text_app.py).

```bash
python -m src.speech2text_app
```

Ouvre l’adresse affichée dans le terminal, puis :

1. Importe `sample-meeting.wav` depuis ton ordinateur.
2. Vérifie la forme d’onde et la durée d’environ 56 secondes.
3. Écoute quelques secondes pour confirmer la présence de parole.
4. Sélectionne **Submit**.
5. Lis la transcription dans le champ **Transcript**.

![Interface de transcription avec l’enregistrement chargé](docs/assets/audio-transcription-interface.png)

La capture montre un fichier chargé avant l’affichage du résultat. La version du cours affiche `output` et **Flag** ; le code local nomme la sortie **Transcript** et désactive le bouton de feedback.

Le composant `gr.Audio(type="filepath")` transmet à `transcript_audio()` le chemin du fichier temporaire. La fonction appelle Whisper et renvoie le texte à `gr.Textbox`. Cette étape fonctionne **sans identifiants IBM**.

## Étape 3 : connecter IBM watsonx

**Fichier :** [simple_llm.py](src/simple_llm.py).

Pour exécuter les étapes utilisant IBM depuis ton PC, renseigne ton propre accès dans `.env` :

```dotenv
WATSONX_APIKEY=your-api-key
WATSONX_PROJECT_ID=your-project-id
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_MODEL_ID=ibm/granite-4-h-small
WATSONX_LAB_MODE=false
APP_HOST=127.0.0.1
APP_PORT=5000
```

Choisis un modèle et une région disponibles pour ton compte. L’identifiant `skills-network` appartient à l’environnement géré du cours ; il ne remplace pas ton propre projet IBM en local. Ne partage pas ton fichier `.env`.

Teste l’accès avant de lancer le traitement complet :

```bash
python -m src.simple_llm
```

`Settings.from_env()` charge la configuration et `get_llm()` crée le client LangChain `WatsonxLLM`. Ce test effectue une véritable requête au service IBM et nécessite une connexion Internet ainsi qu’un accès au modèle configuré.

## Étape 4 : nettoyer et corriger la transcription

**Fichier :** [speech_analyzer.py](src/speech_analyzer.py), section **Helper Functions**.

Deux opérations sont distinctes :

- `clean_transcript()` normalise le texte Unicode et retire les caractères de contrôle indésirables, tout en préservant les accents.
- `product_assistant()` envoie ce texte au modèle IBM pour corriger les erreurs de reconnaissance et les termes financiers lorsque le contexte le justifie.

La fonction originale `remove_non_ascii()` reste dans le code pour comparaison avec le lab. Le traitement final utilise `clean_transcript()` pour conserver des noms comme « José » et des mots comme « réunion ».

Le premier appel IBM utilise `ModelInference.chat` avec un message système et la transcription comme message utilisateur. Les instructions demandent de préserver la langue, les personnes, les chiffres et les décisions, puis de retourner uniquement la transcription corrigée.

Une réponse vide ou explicitement tronquée est rejetée. Les corrections doivent être vérifiées contre l’enregistrement : un modèle peut encore mal interpréter un terme.

## Étape 5 : construire le prompt et la chaîne

**Fichier :** [speech_analyzer.py](src/speech_analyzer.py), section **Prompt Template and Chain**.

`MINUTES_PROMPT` est un `ChatPromptTemplate` dont la variable `{context}` reçoit la transcription corrigée. Il demande quatre sections :

- **Meeting summary** : résumé de la réunion.
- **Key points** : informations importantes.
- **Decisions** : décisions réellement exprimées.
- **Action items** : tâches avec responsables et échéances lorsqu’ils sont mentionnés.

Les responsables et échéances absents sont indiqués comme `Not specified`.

```python
# Connect the prompt, IBM model, and text output parser.
chain = MINUTES_PROMPT | get_llm(settings) | StrOutputParser()

# Supply the corrected transcript as the prompt context.
result = chain.invoke({"context": adjusted})
```

Le prompt prépare les instructions, `WatsonxLLM` appelle le modèle IBM et `StrOutputParser` retourne le texte. Le dictionnaire contient directement la transcription sous `context`, pour éviter d’insérer un dictionnaire imbriqué dans le prompt.

## Étape 6 : lancer l’assistant complet

**Fichier :** [speech_analyzer.py](src/speech_analyzer.py).

Le script conserve les sections du lab : configuration LLM, fonctions utilitaires, prompt et chaîne, pipeline speech-to-text, interface Gradio.

```bash
python -m src.speech_analyzer
```

Le raccourci suivant lance la même application :

```bash
python -m src.app
```

Ouvre [http://127.0.0.1:5000](http://127.0.0.1:5000), importe l’audio, sélectionne **Submit**, puis lis le compte rendu et télécharge le fichier `.txt`.

```mermaid
flowchart TD
    A[Import audio dans Gradio] --> B[Validation du fichier et accès IBM]
    B --> C[Whisper : transcription]
    C --> D[Nettoyage Unicode]
    D --> E[IBM : correction des termes]
    E --> F[LangChain : prompt de compte rendu]
    F --> G[IBM : génération des minutes]
    G --> H[Affichage et téléchargement TXT]
```

`generate_meeting()` coordonne ces étapes. Il vérifie l’accès IBM avant de charger Whisper, limite la longueur du texte, effectue deux appels IBM après la transcription et écrit le résultat en UTF-8 dans un répertoire temporaire propre à chaque requête.

Le modèle par défaut est `openai/whisper-medium`. Pour un essai plus rapide sur un audio anglais, modifie `.env` :

```dotenv
WHISPER_MODEL=openai/whisper-tiny.en
```

Whisper s’exécute sur ton ordinateur ; les étapes de correction et de génération envoient le texte au service IBM. Le projet ne comporte ni base vectorielle, ni recherche documentaire, ni identification des intervenants.

## Exercices

1. **Comparer les transcriptions** : essaie un autre enregistrement et vérifie les noms, chiffres et acronymes contre l’audio. `tiny.en` est réservé à l’anglais ; utilise un modèle multilingue pour d’autres langues.
2. **Comparer les modèles IBM** : change `WATSONX_MODEL_ID` pour un modèle auquel ton compte donne accès, puis relance `src/simple_llm.py` avant l’application complète.
3. **Modifier les paramètres** : compare une limite de sortie différente avec `MAX_NEW_TOKENS`, ou adapte les paramètres de génération dans `get_llm()`. Vérifie l’impact sur la longueur et la fidélité des minutes.
4. **Adapter le prompt** : ajoute une section dans `MINUTES_PROMPT`, sans demander au modèle d’inventer les informations absentes.

## Résoudre les problèmes courants

| Symptôme | Action |
| --- | --- |
| Le navigateur affiche encore les champs `name` et `output` | Arrête `src/hello.py`, lance `src/speech2text_app.py`, puis actualise la page. |
| Le lecteur indique `0:00 / 0:00` | Retire le fichier, vérifie sa lecture sur ton PC et importe à nouveau un vrai MP3/WAV. Consulte le terminal si le problème persiste. |
| Une commande tapée ne se lance pas | Le serveur occupe encore le terminal. Utilise Ctrl+C ou un second terminal avec l’environnement activé. |
| Le port 5000 est occupé | Pour les applications audio, définis `APP_PORT=5001` dans `.env`, puis ouvre `http://127.0.0.1:5001`. `src/hello.py` utilise son port fixé dans le code. |
| Le premier traitement est lent | Attends le téléchargement et le chargement de Whisper ; utilise `tiny.en` pour un essai anglais plus léger. |
| IBM refuse l’accès | Vérifie clé API, projet, région et accès au modèle ; teste avec `src/simple_llm.py`. |
| Le texte dépasse les limites | Utilise un enregistrement plus court ou découpe-le. Les segments audio Whisper ne découpent pas les requêtes texte IBM. |

Le terminal contient les diagnostics utiles. Relance le serveur après une modification du code ou de `.env`.

## Vérification

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
python -m pip check
```

Les tests hors ligne utilisent des réponses contrôlées pour vérifier la validation, les prompts, les erreurs et les téléchargements. Ils ne prouvent pas la qualité d’une véritable génération IBM.

Consulte [README.md](README.md) pour l’architecture et le rôle des composants, et [VALIDATION.md](VALIDATION.md) pour les vérifications réellement effectuées.
