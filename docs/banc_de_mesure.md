# Banc de mesure GOV-AI 2.0 — lot L0

Mise en œuvre des actions **F01 à F04** du registre
`output/memoire/audit_2026-11-22/Registre_actions_GOVAI.csv`, soit le lot L0 du
plan d'action : « établir la référence ».

Objet du lot, tel que le plan le définit : *manifeste, configuration effective,
états des données, journal complet et temps par étape ; profil de test
reproductible*. Sortie attendue : *référence rejouable, budget matériel et
diagnostic des coûts, sans changement de modèle actif*.

Qwen2.5:7b-instruct reste le modèle actif. Aucun modèle n'a été remplacé,
aucun benchmark de génération n'a été lancé par ces travaux.

---

## 1. Ce que chaque action a produit

| Action | Exigence du registre | Livré |
| --- | --- | --- |
| **F01** | Geler sources, empreintes, IDs des passages, révision, modèles et paramètres effectifs sans secrets. Interrompre si un ID gold manque. | `scripts/bench/freeze_manifest.py` |
| **F02** | Chronométrer extraction, embedding, moteurs, fusion, reranker, graphe, web, génération, vérification, TTFT ; relever RAM, VRAM et CPU. | `app/core/instrumentation.py` + points de mesure dans l'orchestrateur, le retrieval, le reranker et la génération |
| **F03** | Profil de test isolé, sans hot reload, un seul essai à la fois. | `docker-compose.bench.yml` |
| **F04** | Enregistrer classements complets avec IDs, scores, contexte, sorties, citations, preuves, versions et statuts de modules. Recalculer toutes les métriques depuis les traces seules. | `app/core/trace_store.py` + `scripts/bench/recompute_from_traces.py` |

Tests : `tests/unit/test_instrumentation.py`, `tests/unit/test_trace_store.py` —
27 tests, tous passants. La suite `tests/unit` compte 27 échecs préexistants
(chunker, prompt_builder, rrf_fusion, model_registry, détection d'injection),
vérifiés identiques sur la révision `74f5e29` avant ces travaux : ce sont des
tests devenus obsolètes vis-à-vis du code, à traiter hors de ce lot.

---

## 2. Marche à suivre pour une campagne

### 2.1 Geler la référence (F01)

```bash
docker exec govai2-api python scripts/bench/freeze_manifest.py
```

Le script écrit `metadata/bench/manifeste_<horodatage>.json` et une copie
`manifeste_courant.json`, puis **interrompt avec le code 1** si un passage
attendu par le jeu annoté est absent des index.

C'est l'exigence la plus importante du lot. Le jeu de 26 questions désigne ses
passages pertinents par `relevant_chunk_ids`, des UUID produits lors d'une
ingestion donnée. Une réindexation en régénère d'autres. Les métriques
continuent alors de se calculer — sur une intersection vide — et publient des
zéros qui se lisent comme une contre-performance du système. `--no-strict`
permet de passer outre en connaissance de cause.

Le manifeste porte une **empreinte** (`fingerprint`) calculée sur les seuls
éléments dont dépend un résultat : révision, paramètres, digests de modèles,
volumétrie des index, empreinte du jeu annoté. Horodatage et mémoire
disponible en sont exclus. Deux exécutions de même empreinte sont comparables ;
deux empreintes différentes signalent qu'un paramètre a bougé.

### 2.2 Lancer le profil de banc (F03)

```bash
BENCH_RUN_LABEL=E1_rerank_10x512 docker compose -f docker-compose.yml -f docker-compose.bench.yml up -d govai-api
```

Le profil est une **surcharge**, à superposer au compose principal, jamais
employée seule. Il change cinq choses :

1. **Plus de `--reload`.** En développement, uvicorn surveille l'arborescence et
   maintient un superviseur en plus du processus applicatif. Deux conséquences
   pour une mesure : la surveillance consomme du CPU sur une machine qui n'en a
   que deux alloués, et une sauvegarde de fichier pendant un essai redémarre le
   serveur — ce qui vide le cross-encoder chargé en mémoire et transforme la
   suite de l'essai en essais froids sans que rien ne le signale.
2. **Un seul worker.** Deux workers se partageraient les 2 Gio du plafond et
   chargeraient chacun leur copie du cross-encoder.
3. **Code monté en lecture seule** (`./app`, `./scripts`), pour qu'une
   modification accidentelle pendant un essai soit impossible, non seulement
   improbable.
4. **`metadata/` et `storage/traces` montés depuis l'hôte**, pour que traces et
   manifestes survivent au conteneur et soient lisibles sans `docker cp`. Ce
   profil remplace aussi le volume nommé `govai_eval` par un montage de
   `./eval` : dans le profil courant, `eval/` vu du conteneur n'est pas le
   dossier de l'hôte, et un rapport écrit par `docker exec` reste invisible.
5. **Journalisation en WARNING.** Le pipeline écrit plusieurs entrées INFO par
   requête ; sur 100 requêtes, l'écriture de journal devient une part mesurable
   de la latence qu'on prétend attribuer au modèle.

Ce qu'il ne change **pas** : les plafonds de ressources (2 CPU / 2 Gio pour
l'API) et les volumes de données. Une mesure prise sous d'autres plafonds ne
décrirait pas le système exploité ; le profil isole l'exécution, il ne la
privilégie pas. Aucune migration de volume pendant une campagne.

Revenir au profil de développement :

```bash
docker compose -f docker-compose.yml up -d govai-api
```

### 2.3 Exécuter l'essai

Les requêtes passant par `/api/v1/query` ou `/api/v1/query/stream` écrivent
chacune une trace dans `storage/traces/traces_<étiquette>_<date>_pid<pid>.jsonl`.

Le PID figure dans le nom de fichier à dessein : la consigne du banc est de ne
mesurer qu'un processus applicatif à la fois, et un second fichier rend une
violation de cette consigne visible dans la liste des fichiers.

### 2.4 Recalculer (F04)

```bash
python scripts/bench/recompute_from_traces.py storage/traces/traces_E1_*.jsonl
```

Ce script ne contacte aucun service : ni Milvus, ni Elasticsearch, ni Ollama, ni
le réseau. Si une métrique publiée ne peut pas être reconstituée ici, c'est que
la trace est incomplète — et c'est la trace qu'il faut corriger, pas la métrique
qu'il faut recalculer autrement.

> **Où sont les traces, selon le profil.** Le profil de banc monte
> `./storage/traces` depuis l'hôte : les traces y sont directement lisibles. Le
> profil de développement, lui, monte `/app/storage` dans un volume nommé —
> `docker exec govai2-api` n'y verra donc pas les traces de l'hôte. Pour
> recalculer hors du profil de banc, lancer un conteneur jetable qui monte le
> projet :
>
> ```bash
> docker run --rm -v "$PWD:/app" -w /app govai2-api:2.0.0-sprint3 \
>   python scripts/bench/recompute_from_traces.py storage/traces/*.jsonl
> ```
>
> Le même piège valait pour `eval/`, monté dans le volume nommé `govai_eval` :
> tout rapport ou jeu de questions écrit par `docker exec` y restait invisible
> depuis l'éditeur et le dépôt. `docker-compose.yml` monte désormais `./eval`
> depuis l'hôte, dans les deux profils — les jeux annotés étant le livrable le
> plus coûteux à reconstituer, ils doivent vivre dans l'arborescence versionnée.

---

## 3. Ce que l'instrumentation mesure

### 3.1 Étapes

Vingt noms d'étapes sont déclarés dans `EXPECTED_STAGES` :

- cycle cognitif : `percevoir`, `comprendre`, `deliberer`, `agir`, `generer`,
  `verifier`, `adapter` ;
- recherche : `retrieval.expand`, `retrieval.sparse`,
  `retrieval.dense.embedding`, `retrieval.dense.search`, `retrieval.fusion`,
  `retrieval.rerank` ;
- reranker : `rerank.model_load`, `rerank.predict` ;
- enrichissements : `graph.enrich`, `web.search`, `survey.outline`,
  `session_documents.retrieve` ;
- génération : `generation.llm`.

Une étape absente de la trace est **listée** dans `stages_not_measured` plutôt
que comptée zéro. L'absence est informative : soit la branche n'a pas été
empruntée (pas de graphe sur du bavardage), soit un point de mesure manque. Les
deux doivent être visibles.

`retrieval.sparse` et `retrieval.dense.*` sont chronométrées séparément bien
qu'exécutées en parallèle : leur somme dépasse donc le temps réel de cette
phase, et c'est voulu. Savoir que le dense coûte 70 ms quand le lexical en coûte
10 oriente l'optimisation ; ne connaître que le maximum des deux ne dit pas
lequel optimiser.

`retrieval.dense.embedding` est distinguée de `retrieval.dense.search` parce que
la première est un appel réseau à Ollama et la seconde un appel à Milvus. C'est
l'embedding qui dominait dans les mesures du 17 septembre, où B1 affichait 74 ms
de médiane contre 10 ms pour B0.

### 3.2 Aucune répartition au prorata

Le défaut que l'audit relève dans la version Sprint 1 du service d'évaluation —
latences de recherche et de génération fixées à 60 % et 40 % du total sans
aucune mesure — est interdit par construction : le temps passé hors de toute
étape instrumentée apparaît dans `non_attribue_ms`, exposé et non lissé. Un test
le vérifie.

Une étape qui échoue conserve sa durée : une requête interrompue après quarante
secondes de reranking les a bien consommées, et l'effacer ferait disparaître le
coût réel des échecs.

### 3.3 TTFT

Relevé au **premier token de contenu**, pas au premier événement du flux :
Ollama émet des lignes au contenu vide, et les compter annoncerait un délai que
l'usager ne voit pas.

### 3.4 Compteurs d'Ollama

La trace conserve `load_duration`, `prompt_eval_count`, `prompt_eval_duration`,
`eval_count`, `eval_duration` et `done_reason`. Ils apportent trois choses
qu'un chronomètre extérieur ne peut pas donner :

- **froid contre chaud** : `load_duration > 1 s` signifie que les poids ont été
  chargés pendant la requête. La validation de F02 exige cette distinction, et
  mélanger les deux produit une médiane qui ne décrit aucune des deux
  situations. `recompute_from_traces.py` les sépare.
- **débit réel** en tokens/seconde, au lieu d'un comptage de caractères.
- **réponse tronquée** : `done_reason == "length"` signifie que la réponse a
  été coupée à `num_predict`. La juger sur sa complétude sans le savoir
  attribuerait au modèle une lacune qui vient du plafond de tokens.

### 3.5 Ressources

Un fil d'échantillonnage relève toutes les 250 ms : RSS du processus, RAM
système utilisée et disponible, swap, CPU. La VRAM est relevée une fois sur
quatre, parce que chaque appel à `nvidia-smi` crée un processus et qu'en
échantillonner à 250 ms coûterait plus de CPU que ce que l'on mesure.

Un relevé pris en fin de requête manquerait le pic — et c'est le pic qui décide
si la mesure tient sous le plafond de 2 Gio.

Désactivé par défaut (`BENCH_RESOURCE_SAMPLING=false`) : un fil de plus par
requête est acceptable sur un banc, pas en service courant.

---

## 4. Ce que la trace contient

Une trace est suffisante si, l'ayant seule, on peut répondre à :

- quels passages ont été renvoyés, dans quel ordre, avec quels scores à chaque
  étape (dense, lexical, RRF, reranker, final) ?
- le reranker a-t-il été appliqué, ou le système a-t-il replié sur RRF ?
- quel texte exact le modèle a-t-il reçu ?
- quelles assertions la réponse cite-t-elle, et vers quoi ?
- sous quels modèles, paramètres et plafonds tout cela s'est-il passé ?

Trois points méritent d'être signalés.

**Les scores valant `None` sont conservés.** L'absence de `rerank_score` sur un
passage est l'information qui prouve que le cross-encoder n'est pas passé par
là ; la remplacer par un zéro la perdrait.

**Le texte des passages est conservé entier** par défaut
(`BENCH_TRACE_CONTEXT_CHARS=0`). Sans lui, aucun score d'ancrage ne peut être
recalculé hors ligne et la trace manque son objet.

**Chaque module porte un statut** parmi `non_sollicite`,
`sollicite_sans_resultat`, `sollicite_avec_resultat`, `en_echec`. L'audit note
qu'« un appel KNOWLEDGE_GRAPH sans preuve utile n'est pas compté comme
succès » : distinguer « le graphe n'a rien apporté » de « le graphe était
injoignable » est la condition pour ne pas compter un échec comme une
abstention. Ces deux situations appellent des décisions opposées.

Le score de confiance est accompagné de sa provenance :
`"copie du score de recherche (state.retrieval_score)"`, et `calibrated: false`.
L'orchestrateur recopie en effet le score de recherche (action **G01**, lot L1) ;
la trace le dit pour que ce chiffre ne soit pas publié comme une mesure
d'ancrage.

---

## 5. Classement des réponses (contribution à G03)

`recompute_from_traces.py` classe chaque requête en quatre catégories
disjointes :

| Catégorie | Signification |
| --- | --- |
| `echec_technique` | une exception a interrompu le pipeline |
| `refus_justifie` | injection détectée ou question hors domaine |
| `abstention_faute_de_passages` | aucun passage récupéré |
| `repondu_sans_citation` | réponse rédigée, aucune citation résolue |
| `repondu_avec_citations` | réponse rédigée et citée |

Le runner d'évaluation actuel pose `refusal = not response.citations` : il compte
donc comme refus une panne technique, une absence de passages et une réponse
rédigée sans citation. Ces trois situations appellent des décisions opposées —
corriger un service, enrichir le corpus, contraindre le prompt — et les
additionner sous un « taux de refus » les rend indiscernables.

Le reclassement est pour l'instant fait **au recalcul**, pas dans
`evaluation_service.py` : corriger le runner relève de l'action G03 du lot L1.

---

## 6. Constats établis en montant le banc

Ce ne sont pas des mesures de performance : ce sont des états relevés le
22 novembre 2026, qui conditionnent la validité des mesures à venir.

### 6.1 Trois dépôts, trois volumétries

| Dépôt | Passages | Ce qu'il représente |
| --- | --- | --- |
| PostgreSQL `chunks` | 1 226 | ce que l'ingestion a produit |
| Milvus | 1 228 | ce qui est trouvable en recherche dense |
| Elasticsearch | 1 230 | ce qui est trouvable en recherche lexicale |

Écart maximal : 4 passages. La fusion RRF suppose deux univers identiques ;
**B0, B1 et B2 ne sont donc pas strictement comparables**. Un passage peut
exister sans être trouvable, ou être trouvable par une seule voie.

L'ingestion peut produire cet écart sans échouer : `IngestionStatus.PARTIAL`
existe précisément pour cela, mais rien ne le remonte. Diagnostic à mener au
lot L2 (actions **I01**, **I02**, **I03**). Le manifeste signale désormais
l'écart à chaque gel.

### 6.2 Le jeu annoté est utilisable

34 passages gold distincts sur 26 questions, **tous retrouvés** dans Milvus et
dans Elasticsearch. La référence est rejouable en l'état.

### 6.3 Le reranker ne peut pas aller sur GPU en l'état

`torch 2.13.0+cpu`, `cuda_compiled: None`, `cuda_available: false`. Passer
`RERANKER_DEVICE=cuda` ne suffira pas : il faut une image avec un torch CUDA et
un accès matériel, dans un profil distinct — ce que l'audit indiquait déjà et
que le manifeste permet maintenant de constater **avant** l'essai.

### 6.4 Git n'est pas disponible dans le conteneur

Les mesures sont prises dans le conteneur, où le binaire `git` est absent. Le
manifeste lit donc `.git` directement pour récupérer la révision, et déclare
`dirty: null` avec un motif explicite : la propreté de l'arbre n'y est pas
vérifiable, et un « propre » supposé serait pire que pas d'information.

### 6.5 Première décomposition d'une requête complète

Relevé le 22 novembre 2026, profil de banc, essai froid, question
« Qu'est-ce qu'un crime ou délit flagrant ? » (`/api/v1/query`, sans web).
**Ce n'est pas une campagne** : une requête ne fonde aucune médiane. C'est la
vérification que l'instrumentation mesure bien, et le premier diagnostic de
coûts attendu du lot L0.

| Étape | Durée | Part |
| --- | --- | --- |
| `generation.llm` | 178,1 s | 64 % |
| `retrieval.rerank` | 95,4 s | 34 % |
| — dont `rerank.predict` (20 candidats) | 72,3 s | |
| — dont `rerank.model_load` (à froid) | 23,0 s | |
| `retrieval.dense.embedding` | 3,7 s | |
| `retrieval.dense.search` (Milvus) | 0,22 s | |
| `retrieval.sparse` (Elasticsearch) | 0,17 s | |
| **Total** | **279,0 s** | |

**Temps non attribué : 10,5 ms sur 279 s.** L'instrumentation rend compte de
99,996 % de la durée ; aucune étape n'est reconstituée par répartition.

Compteurs d'Ollama sur cette requête : chargement 44,3 s, évaluation du prompt
44,9 s pour 2 489 tokens, génération 87,6 s pour 309 tokens, soit
**3,53 tokens/seconde**.

Deux enseignements pour la suite du plan :

- **La génération pèse presque le double du reranker.** L'essai E1 vise une
  réduction de 50 % de la médiane du reranker ; appliquée à ces chiffres, elle
  ferait gagner 48 s sur 279, soit 17 %. L'ordre des priorités du plan reste
  défendable — le reranker est le poste le plus réductible à qualité connue —
  mais l'objectif d'interactivité ne peut pas être atteint par là seul.
- **L'embedding de la requête domine la recherche d'un facteur 17** (3,7 s
  contre 0,22 s pour Milvus). C'est bien un appel réseau à Ollama, non la
  recherche vectorielle, qui coûte. Mesuré une seconde fois, il est monté à
  12,7 s : forte variance, cohérente avec la pression mémoire ci-dessous.

En diffusion (`/api/v1/query/stream`), le **TTFT mesuré est de 145,3 s** :
97 s de récupération et reclassement, puis l'évaluation du prompt avant le
premier token. L'avertissement de l'audit — « ne pas promettre 3 secondes de
réponse complète sur cette machine » — est confirmé par la mesure.

### 6.6 Le processus API atteint son plafond mémoire

Pic de RSS du processus : **2 086 Mio pour un plafond de 2 048 Mio**, avec
**1 540 Mio de swap** utilisés et un CPU moyen de 134 % (pic 251 %) sur les
2 cœurs alloués.

Le chargement du cross-encoder dans un conteneur de 2 Gio place donc le
processus en pression mémoire permanente, et une part des 72 s de
`rerank.predict` s'explique par là. Toute mesure de latence du reranker sur ce
banc est une mesure sous pression mémoire, ce qui doit être écrit dans le
mémoire plutôt que déduit après coup.

À vérifier au lot L3 avant d'attribuer au modèle un coût qui vient du plafond :
relever si un plafond de 3 ou 4 Gio supprime le swap, et de combien la médiane
du reranker baisse alors — à qualité constante.

La VRAM n'a pas pu être relevée : `nvidia-smi` est absent du conteneur. Le
relevé GPU doit se faire depuis l'hôte, en parallèle de l'essai.

### 6.7 Le streaming et le non-streaming ne donnent pas la même confiance

Sur une requête de bavardage, la trace montre `retrieval_score = 1.0` et
`confidence_score = 0.0`, avec `verifier` et `adapter` dans
`stages_not_measured`.

En cause : le chemin diffusé retourne directement après `_generer` pour les
plans `REFUSE_INJECTION`, `REFUSE_OUT_OF_SCOPE` et `ANSWER_CHITCHAT`, sans
passer par VÉRIFIER ni ADAPTER. Le chemin non diffusé les exécute et rapporte
1.0. La même question, posée sur les deux routes, ne produit donc pas la même
valeur de confiance, et le tour n'est pas persisté côté diffusion.

Sans effet visible pour l'usager — la réponse de bavardage n'utilise pas la
confiance — mais c'est une divergence de comportement entre deux routes, qui
relève de l'action **G07** (« rendre le streaming honnête », lot L2). Signalé
ici parce que c'est l'instrumentation qui l'a fait apparaître.

### 6.8 L'image de service n'embarque pas pytest

Les tests ne pouvaient s'exécuter ni dans le conteneur (pas de pytest) ni sur
l'hôte Windows (pas de structlog, pymilvus, sentence-transformers). Le
`Dockerfile` accepte désormais `--build-arg INSTALL_DEV=true` pour produire une
image identique au service, plus la suite de test. L'image de production reste
inchangée.

---

## 7. Réglages

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `BENCH_RESOURCE_SAMPLING` | `false` | relevé RAM/VRAM/CPU pendant la requête (F02) |
| `BENCH_SAMPLE_INTERVAL_MS` | `250` | période d'échantillonnage |
| `BENCH_TRACE_ENABLED` | `false` | écriture d'une trace par requête (F04) |
| `BENCH_TRACE_PATH` | `./storage/traces` | dossier des traces |
| `BENCH_TRACE_CONTEXT_CHARS` | `0` | caractères conservés par passage ; 0 = entier |
| `BENCH_RUN_LABEL` | `""` | étiquette de campagne, reportée dans chaque trace |

Tous désactivés par défaut : l'instrumentation ne ralentit pas le service
courant. `docker-compose.bench.yml` les active.

---

## 8. Ce que ce lot ne fait pas

- **Il ne mesure rien.** Aucun chiffre de performance n'est produit ici. L'objet
  de L0 est de rendre une mesure possible et rejouable.
- **Il ne corrige pas les métriques.** `faithfulness` reste un recouvrement de
  bigrammes, `citation_precision` une correspondance de noms de fichiers, la
  confiance une copie du score de recherche. Le recalcul les nomme d'après ce
  qu'elles mesurent (`recouvrement_bigrammes`) mais ne les remplace pas : c'est
  le lot L1 (actions **G01**, **G03**, **P03**).
- **Il ne corrige aucun défaut applicatif.** Statuts d'ingestion (**I01**,
  **I02**), autorisations sur les sessions (**M01**), redirections du lecteur web
  (**W01**, **W06**), affichage des relations du graphe (**K04**) relèvent du
  lot L2.
- **Il n'élargit pas le jeu de questions.** Les 26 questions restent un jeu de
  régression ; la référence indépendante est l'action **D01** du lot L1, et
  suppose deux annotateurs juristes.
- **Il ne traite pas les 124 scans** du corpus (voir `docs/corpus/README.md`) :
  l'OCR est l'action **I04**.
