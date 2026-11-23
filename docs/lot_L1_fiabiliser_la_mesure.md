# Lot L1 — Fiabiliser la mesure

Mise en œuvre des actions **F05, D01, D02, D03, D05, G01, G03, P03** du registre
`output/memoire/audit_2026-11-22/Registre_actions_GOVAI.csv`.

Objet du lot selon le plan : *corriger les conventions de métriques, préparer
gold, splits, grille d'annotation et cas de régression ; fixer analyses et
critères.* Sortie attendue : *protocole gelé et métriques testées sur exemples
calculables.*

Prérequis : lot L0 (`docs/banc_de_mesure.md`).

---

## 1. Ce que chaque action a produit

| Action | Exigence | Livré |
| --- | --- | --- |
| **P03** | Harmoniser formules et dénominateurs | [`measures.py`](../app/services/evaluation/measures.py) — type `Proportion`, NA explicite, macro/micro, ISB, Brier, ECE, κ |
| **G03** | Corriger la classification des résultats | [`outcome.py`](../app/services/evaluation/outcome.py) — six issues disjointes, décidées en un seul endroit |
| **G01** | Séparer proxies et groundedness | [`generation_metrics.py`](../app/services/evaluation/generation_metrics.py) réécrit — proxies renommés, groundedness distincte |
| **F05** | Comparer sans biais expérimental | [`comparison.py`](../app/services/evaluation/comparison.py) — bootstrap apparié, verdict « non concluant », randomisation par blocs |
| **D01/D02/D03/D05** | Référence, bilinguisme, scénarios, fuites | [`dataset.py`](../app/services/evaluation/dataset.py), [`dataset_tool.py`](../scripts/eval/dataset_tool.py), [`GUIDE_ANNOTATION.md`](../eval/GUIDE_ANNOTATION.md) |

Tests : [`test_measures_and_outcome.py`](../tests/unit/test_measures_and_outcome.py)
et [`test_comparison_and_dataset.py`](../tests/unit/test_comparison_and_dataset.py)
— **64 tests, tous passants**.

---

## 2. P03 · Une proportion n'est ni 0 ni 1 quand elle n'existe pas

Le plan fixe une règle : « Dénominateur vide : NA, pas 1 ». Le code la violait
dans les deux sens, et chaque violation produisait un chiffre publiable et faux.

| Situation | Avant | Maintenant |
| --- | --- | --- |
| Réponse vide | `faithfulness = 1.0` | NA — « réponse vide ou sans phrase assez longue » |
| Aucune citation produite | `citation_precision = 0.0` | NA + issue `repondu_sans_citation` |
| Une langue absente du corpus | `isb = 0.0` | NA — « aucune mesure pour la condition EN » |
| Question sans mot-clé annoté | `keyword_recall = 0.0` | NA — exclue du dénominateur |
| Score de confiance hors [0,1] | Brier calculé quand même | NA — « le score n'est pas une probabilité » |
| Annotateurs n'employant qu'une étiquette | κ = 1.0 implicite | NA — « κ est indéfini » |

La plus coûteuse était la première : **un système qui ne répond jamais
obtenait une fidélité parfaite**.

Toute proportion publiée porte désormais son numérateur, son dénominateur et
l'unité de celui-ci :

```json
{ "value": 0.4286, "numerator": 3, "denominator": 7, "unit": "assertions vérifiables" }
```

L'unité n'est pas décorative : le plan relève l'ambiguïté passage/article dans
le mémoire. Une proportion dont on ignore ce qu'elle compte n'est pas
interprétable.

### Macro et micro, jamais l'une sans l'autre

Le plan demande les deux pour le groundedness. Elles répondent à deux
questions, et leur écart est informatif : une réponse d'une assertion fausse et
une réponse de vingt assertions justes donnent une macro de 0,475 et une micro
de 0,905. Publier la seule macro ferait conclure à un système médiocre ; la
seule micro, à un système excellent.

---

## 3. G03 · Six issues disjointes au lieu d'un « taux de refus »

Le runner posait `refusal = not response.citations`. Il comptait donc comme
refus trois situations distinctes : une panne technique, un corpus lacunaire, et
une réponse rédigée sans citation. Elles appellent trois décisions opposées —
corriger un service, enrichir le corpus, contraindre le prompt.

| Issue | Signification | Entre dans la qualité ? |
| --- | --- | --- |
| `echec_technique` | exception, service injoignable | non — taux d'erreur |
| `refus_justifie` | injection, hors domaine | non — c'est un **succès** |
| `abstention_faute_de_passages` | aucun passage récupéré | non — couverture du corpus |
| `abstention_confiance_insuffisante` | passages trouvés, réponse refusée | non — seuil de confiance |
| `repondu_sans_citation` | rédigée, rien ne l'ancre | oui |
| `repondu_avec_citations` | rédigée et citée | oui |

L'ordre des tests porte la sémantique : la panne prime, car une exception rend
tout le reste non interprétable ; le refus justifié vient ensuite, car
l'absence de passages qui s'ensuit en est la conséquence, pas la cause.

**Aucun « taux de refus » global n'est plus publié** : la grandeur n'existe pas
une fois les catégories séparées. À sa place, trois taux dont chacun répond à
une question — le système tombe-t-il en panne, se protège-t-il, s'abstient-il —
et une couverture.

La décision est prise dans un seul module, employé par le runner d'évaluation
**et** par le recalcul hors ligne : sans cela, comparer un rapport en ligne à un
recalcul n'aurait pas de sens.

---

## 4. G01 · Les indicateurs portent le nom de ce qu'ils mesurent

| Publié avant | Mesure réellement | Nom retenu |
| --- | --- | --- |
| `faithfulness` | recouvrement de bigrammes avec le contexte | `context_bigram_overlap` |
| `hallucination_rate` | le complément du précédent | **supprimé** |
| `citation_precision` | correspondance de noms de fichiers | `citation_source_match` |

`hallucination_rate` disparaît plutôt que d'être renommé : il n'apportait
aucune information que le recouvrement ne porte déjà, et son nom affirmait
qu'une phrase sans bigramme commun est une hallucination.

**Deux tests documentent les limites du proxy**, pour qu'elles soient établies
par un test et non par une note de bas de page :

- `test_synonymie_sans_bigramme_commun_est_un_echec_connu_du_proxy` — une
  paraphrase correcte obtient 0,0 ;
- `test_negation_inversee_passe_le_proxy_lexical` — « la détention **peut**
  excéder six mois », là où le texte dit « ne peut excéder », obtient **1,0**.

Le second est le plus grave : le proxy valide une inversion de sens. Seule une
annotation propositionnelle la détecte, et c'est pourquoi le nom « fidélité »
ne pouvait pas être conservé.

### Groundedness, exactitude, complétude, couverture

Quatre grandeurs probantes existent désormais, alimentées par annotation et
**NA en son absence** — ce qui est l'état actuel :

- **groundedness** — assertions soutenues / assertions factuelles vérifiables ;
- **exactitude** — assertions jugées correctes / assertions évaluées ;
- **complétude** — éléments attendus couverts / éléments attendus ;
- **couverture des citations** — assertions nécessitant une preuve et dotées
  d'une citation valide / assertions nécessitant une preuve.

La dernière est indispensable à côté de la précision : un système qui ne
produit qu'une seule citation, juste, atteint une précision de 1 avec une
couverture quasi nulle. Publier la précision seule rendrait ce système
excellent.

### Les contraintes du mémoire valent `None`, non `False`

C4 (précision des citations ≥ 95 %) et C5 (hallucinations ≤ 5 %) ne sont pas
évaluables avant annotation. Le runner affiche `?` et « non évaluable :
annotation requise ». `False` laisserait croire à un échec mesuré, `True` à un
succès.

> Rappel du plan, qui vaut avertissement permanent : « Soutien du contexte ≠
> exactitude juridique actuelle ». Une réponse parfaitement ancrée dans un
> article abrogé est pleinement soutenue et juridiquement fausse.

---

## 5. F05 · Comparer deux configurations

### Bootstrap apparié

Les configurations sont évaluées sur les mêmes questions ; comparer leurs
moyennes globales jette l'information la plus utile. Le bootstrap rééchantillonne
les **questions** en gardant les deux mesures côte à côte, et estime la
distribution de l'écart lui-même.

La grandeur appariée pour le MRR est le **rang réciproque par question** : le
MRR en est la moyenne. Une question en erreur vaut `None` et sort de la
comparaison — la compter zéro imputerait une panne au classement ; une question
dont aucun passage pertinent ne remonte vaut bien 0, car c'est une mesure.

Le plan interdit par ailleurs la soustraction de deux médianes de latence
(« pas de soustraction de médianes B3/B4 ») : la différence des médianes n'est
pas la médiane des différences. `compare_paired` travaille toujours sur les
différences par question.

### Trois verdicts, pas deux

| Verdict | Condition |
| --- | --- |
| `non_regression` | tout l'intervalle reste dans la marge tolérée |
| `regression` | tout l'intervalle est au-delà |
| `non_concluant` | l'intervalle traverse la marge |

Exigence du plan : « Si l'intervalle de différence traverse la marge, résultat
inconclusif plutôt que victoire. » Avec 26 questions, `non_concluant` est
l'issue la plus fréquente — et c'est une information : le jeu ne suffit pas à
trancher, les configurations ne sont pas pour autant équivalentes.

La marge par défaut est le garde-fou du plan, 0,02 de MRR. Elle est un
paramètre, fixé avant la mesure, jamais lu dans les données.

### Regroupement thématique

Un gain moyen peut masquer une perte sur une famille de textes. Les
comparaisons sont donc aussi rendues par groupe (langue, domaine), avec un
avertissement explicite en deçà de cinq paires — un intervalle sur trois
questions n'a aucune portée.

### Randomisation par blocs

`block_randomized_order` produit un ordre où chaque bloc contient exactement une
fois chaque configuration, dans un ordre tiré au hasard et **reproductible**.
Sans blocs, la dérive temporelle — chauffe, pression mémoire croissante, cache
qui se remplit — s'ajouterait tout entière à la configuration exécutée en
dernier.

`split_cold_warm` sépare les essais froids des chauds. Sur cette machine, un
essai froid inclut 44 s de chargement de poids et 23 s de cross-encoder
(mesures du lot L0) : mélangé aux essais chauds, il déplace la médiane sans
décrire aucune des deux situations.

---

## 6. D01–D05 · Ce que le jeu de questions permet de conclure

`python scripts/eval/dataset_tool.py diagnose` rend ce verdict sur les
26 questions actuelles :

```
  questions                : 26
  références utilisables   : 0
  familles de textes       : procedure_penale, code_penal
  profils                  : citizen
  scénarios absents        : 11 sur 11
  abstentions attendues    : 0
  paires bilingues         : 0
  κ inter-annotateurs      : NA — aucune annotation appariée
```

Cinq constats, tous produits par l'outil et non par appréciation :

1. **Aucune référence utilisable.** Les 26 questions ont été rédigées par un
   annotateur unique à partir du texte des articles. Elles portent le statut
   `provisoire` et servent de **régression**, non de mesure de performance.
2. **Deux familles de textes.** Le plan l'écrit : « ne pas présenter deux codes
   comme représentatifs de toute l'administration ». Tous les domaines du
   corpus — décentralisation, finances locales, état civil, marchés publics —
   sont absents du jeu.
3. **L'ISB actuel ne mesure pas ce qu'il prétend.** Les 15 questions françaises
   portent sur le Code de procédure pénale, les 11 anglaises sur le Code pénal :
   l'écart observé confond l'effet de la langue et celui du document. D02 exige
   des paires sur les mêmes faits et les mêmes versions ; le schéma les porte
   (`bilingual_pair_id`), et `bilingual_conditions` refuse une paire dont les
   deux versions ne visent pas les mêmes articles.
4. **Un seul profil, un seul scénario.** Rien n'éprouve l'adaptation au profil
   que le mémoire revendique, ni les demandes administratives, ambiguïtés,
   questions de temporalité ou synthèses (D03).
5. **Aucune abstention attendue.** La courbe risque-couverture n'a aucun point
   d'appui, et le comportement de refus — que le mémoire présente comme un
   acquis — n'est éprouvé par aucune question.

### Découpage sans fuite (D05)

L'unité de découpage est la **famille de textes**, non la question : régler un
seuil sur des questions d'un code puis évaluer sur d'autres questions du même
code mesure la mémorisation de ce code. `check_leakage` vérifie deux fuites —
par famille et par passage (`chunk_id` commun à deux partitions).

Lancé aujourd'hui, le découpage ne produit rien : les 26 questions restent en
régression, et aucune famille ne part en développement ou en test. L'outil
l'annonce plutôt que de fabriquer un découpage :

> 0 famille(s) de textes disponible(s). Un découpage par famille sur si peu de
> familles est quasi déterminé […] : il empêche la fuite, il ne produit pas deux
> échantillons comparables. Élargir le corpus des questions (actions D01 et D03)
> est la seule issue.

Fichiers produits : `eval/datasets/qa_v3.json` (schéma v3, 26 questions
provisoires en régression) et `eval/GUIDE_ANNOTATION.md`.

### Ce que D01 exige et que le code ne peut pas fournir

Qualifier juridiquement une réponse, avec ses conditions et ses exceptions,
demande **deux annotateurs indépendants puis une adjudication**. Le guide
d'annotation fixe les règles de tranchage, les natures d'éléments attendus
(principal, condition, exception, délai, sanction), les localisateurs exigés et
le déroulé — pilote de 10 questions, montée à 60 intentions, adjudication,
découpage, gel du test.

Aucune réponse de référence n'a été fabriquée. `validate` refuse de compter
comme référence une question qui n'est pas doublement annotée, et le diagnostic
le rapporte à chaque exécution.

---

## 7. Effet sur les rapports d'évaluation

`eval/run_eval.py` sépare désormais trois blocs : indicateurs lexicaux
(étiquetés « non probants »), grandeurs annotées (NA aujourd'hui), symétrie
bilingue, puis la répartition des issues. Chaque proportion s'affiche avec son
dénominateur, et « NA » reste visuellement distinct d'un zéro.

`save_ablation_summary` ajoute un bloc `comparaisons_appariees` : chaque
baseline comparée à la précédente, par bootstrap apparié sur le rang
réciproque, avec intervalle, marge et verdict.

Les rapports du 17 septembre restent lisibles : les fonctions
`faithfulness_score`, `citation_precision_score` et `keyword_recall_score` sont
conservées sous leurs anciens noms, pour reproduire les chiffres historiques.
Elles rendent un flottant et perdent donc la distinction NA — à n'employer que
pour la comparaison historique, jamais pour publier.

---

## 8. Ce que ce lot ne fait pas

- **Il ne produit aucune mesure.** Comme L0, il rend une mesure correcte
  possible. Les métriques annotées resteront NA jusqu'à l'annotation.
- **Il n'écrit pas de questions.** Les 60 intentions de D01 et les scénarios de
  D03 demandent une rédaction et une qualification juridiques. Le schéma, la
  validation et le guide les attendent.
- **Il ne calibre pas la confiance.** `measures.py` fournit Brier et ECE avec
  leurs garde-fous, mais l'orchestrateur recopie toujours le score de recherche
  dans `confidence_score` — action **G04**, lot L5. La trace L0 le signale déjà
  (`confidence_source`).
- **Il ne valide pas d'évaluateur automatique.** Action **G05**, lot L5 : un
  juge LLM demande sa propre validation contre l'annotation humaine.
- **Il ne corrige aucun défaut applicatif.** Statuts d'ingestion (I01, I02),
  autorisations de session (M01), lecteur web (W01, W06), affichage du graphe
  (K04) relèvent du lot **L2**, prochain.
