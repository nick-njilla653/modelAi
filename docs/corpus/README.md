# Corpus documentaire GOV-AI 2.0

**572 actes camerounais**, inventoriés et classés le 23 novembre 2026 par
`scripts/corpus/inventory_corpus.py` puis `scripts/corpus/organize_corpus.py`.

Sources d'origine : `docs/ToChunks/` (193 fichiers), `docs/PRC/` (247, Présidence
de la République), `docs/PM/` (122, Premier Ministre) et
`docs/Conférence Annuelle 2025/` (10, MINFI).

Aucun fichier n'a été modifié : seuls les emplacements ont changé, et chaque
déplacement est consigné dans `metadata/corpus/journaux/`.

---

## 1. Ce qui est exploitable aujourd'hui

| | Fichiers | Volume | Pages |
| --- | --- | --- | --- |
| **Indexables en l'état** | **277** | 0,62 Gio | 4 542 |
| À OCRiser avant indexation | 258 | 1,78 Gio | 3 247 |
| Doublons en quarantaine | 37 | | |
| **Total** | **572** | 2,54 Gio | |

**Les 277 fichiers indexables couvrent les deux langues** : 128 documents
bilingues FR/EN, 110 en français seul, **39 en anglais seul**. C'est un
changement d'état : avec le seul dossier `ToChunks`, le corpus ne contenait
aucun document en anglais seul, et les mesures EN→EN du mémoire n'avaient aucun
support. Les conditions bilingues de l'action **D02** sont désormais
constituables.

---

## 2. Comment lire l'arborescence

**Premier niveau — hiérarchie normative camerounaise**, numérotée pour que le
tri alphabétique soit un tri par autorité du texte. C'est elle qui décide quel
texte l'emporte en cas de contradiction, et le reranker s'en sert
(`RerankingService._compute_metadata_weight`).

| Dossier | Indexables | À OCRiser |
| --- | --- | --- |
| `01_constitution` | 1 | — |
| `02_loi_organique` | — | — |
| `03_loi` | 48 | 62 |
| `04_ordonnance` | 2 | 2 |
| `05_acte_ohada` | 2 | 2 |
| `06_convention` | 13 | 5 |
| `07_decret` | 161 | 144 |
| `08_arrete` | 28 | 26 |
| `09_circulaire` | 6 | 5 |
| `10_note_de_service` | 3 | 3 |
| `11_jurisprudence` | — | — |
| `12_guide_procedure` | 2 | 1 |
| `13_formulaire` | — | — |
| `99_autre` | 11 | 8 |

Le décret domine largement : c'est l'instrument ordinaire de l'exécutif
camerounais, et les corpus PRC et PM en sont presque exclusivement composés.

`01_constitution` ne contient qu'un fichier, et c'est correct : la Loi n° 96/06
du 18 janvier 1996 portant révision de la Constitution du 2 juin 1972. Elle est
formellement une loi, mais c'est sous « Constitution » qu'on la cherche — le
classement suit l'usage documentaire. Voir §6 sur ce qu'il a fallu corriger pour
que ce dossier ne contienne que cela.

**Second niveau — domaine métier.** Le dossier source `justice/` mélangeait ces
domaines ; le classement porte sur le fond du texte, pas sur son origine de
téléchargement.

| Domaine | Indexables | À OCRiser |
| --- | --- | --- |
| `relations_internationales` | 72 | 32 |
| `decentralisation` | 57 | 97 |
| `autre` | 36 | 12 |
| `finances_publiques` | 25 | 26 |
| `sante_social_education` | 23 | 20 |
| `amenagement_environnement` | 18 | 16 |
| `electoral_institutionnel` | 14 | 19 |
| `numerique_telecoms` | 9 | 6 |
| `transport_aviation` | 7 | 2 |
| `pme_investissement` | 6 | 5 |
| `fonction_publique` | 5 | 7 |
| `justice_penal` | 4 | 11 |
| `etat_civil` | 1 | 5 |

`relations_internationales` est le premier domaine, et ce n'était pas prévu :
les actes de la Présidence sont pour un tiers des décrets de ratification —
traités, accords de prêt, conventions multilatérales. Sans ce domaine, ils
tombaient tous dans « autre », qui devenait le premier poste du corpus sans
rien signifier.

**Nom de fichier** : `type-numéro-date-intitulé[-langue].pdf`. Numéro et date en
tête, pour qu'un tri alphabétique au sein d'un type soit un tri chronologique.

---

## 3. Deux dossiers à part

### `_a_ocriser/` — 258 fichiers, 3 247 pages

**Ces fichiers ne sont pas indexables en l'état.** Ce sont des scans : leur
couche texte est vide ou quasi vide, et le pipeline d'ingestion en produirait
des passages vides.

Ils sont en revanche **correctement classés** : leur type, leur numéro, leur
date et leur domaine ont été établis sur le texte reconnu par OCR (§4) croisé
avec le nom d'origine (§5). Ils conservent la même arborescence type/domaine à
l'intérieur de `_a_ocriser/`, et rejoindront l'arborescence principale une fois
OCRisés intégralement et vérifiés.

Répartition : 144 décrets, 62 lois, 26 arrêtés, 5 conventions, 5 circulaires,
3 notes de service, 2 ordonnances, 2 actes OHADA, 1 guide, 8 non qualifiés.
Domaine dominant : décentralisation (97).

### `_quarantaine/doublons/` — 37 fichiers

Même contenu (empreinte SHA-256 identique) ou même acte (même type, même numéro
normalisé, même date) qu'un fichier retenu. Conservés, non supprimés : la
décision est consignée dans le manifeste avec le fichier retenu en regard.

Ce nombre est passé de 26 à 37 une fois le registre d'identité en place (§5) :
deux copies du même acte, l'une en PDF texte et l'autre scannée, ne se
reconnaissaient pas tant que la seconde avait perdu son numéro.

La normalisation des numéros fait le reste : `0011/A/MINDDEVEL` et
`00011AMINDDEVEL` donnent la même clé.

---

## 4. Reconnaissance de caractères (action I04)

**288 scans passés à l'OCR, 288 exploitables, aucun échec.**

| Mesure | Valeur |
| --- | --- |
| Pages reconnues | 767 |
| Temps par page (médiane) | 4,2 s |
| Temps par page (maximum) | 65,7 s |
| Confiance Tesseract (médiane) | 90,3 |
| Confiance Tesseract (minimum) | 64,9 |

> Ces temps et confiances proviennent du **premier** passage, le seul où l'OCR a
> réellement tourné. Les passages suivants servent les 767 pages depuis le
> cache, et `_summarize_ocr` n'en rend alors aucune mesure — le coût par page
> d'un passage caché ne décrirait pas l'OCR. C'est voulu, mais cela signifie que
> le manifeste courant porte ces champs à `null` : les valeurs ci-dessus sont la
> référence.

Moteur : Tesseract 5.5.0, langues `fra+eng` en une seule passe — beaucoup
d'actes camerounais étant bilingues dans un même document, séparer les passes
doublerait le coût sans gain. Rendu à 300 ppp : en deçà de 200, la
reconnaissance des chiffres et des signes diacritiques se dégrade, et les
numéros d'actes comme les dates en dépendent entièrement.

### Pourquoi trois pages par scan

Classer un acte demande son **préambule** : type, numéro, date, intitulé. Ces
quatre éléments tiennent sur la première page, deux au plus quand un bordereau
de transmission précède. OCRiser les 3 247 pages des scans coûterait près de
quatre heures de CPU pour produire 99 % de texte dont le classement n'a aucun
besoin.

L'OCR intégral reste nécessaire **avant indexation**. C'est un travail distinct,
que `--ocr-pages 0` lance quand le banc sera prêt :

    python scripts/corpus/inventory_corpus.py --source docs --ocr --ocr-pages 0

Le cache est partagé : les 767 pages déjà reconnues ne le seront pas deux fois.

### Ce que ces chiffres ne sont pas

La confiance Tesseract est un **indicateur d'exploitabilité**, pas un taux
d'erreur. CER et WER exigent une transcription de référence établie à la main,
que personne n'a produite pour ce corpus. L'action I04 appelle cette campagne
sur un petit lot stratifié ; l'outil et les temps sont là, la vérité terrain
n'y est pas.

---

## 5. Traçabilité

| Fichier | Rôle | Versionné |
| --- | --- | --- |
| `metadata/corpus/identity_ledger.json` | empreinte → nom d'origine du fichier | oui |
| `metadata/corpus/journaux/classement_*.json` | opérations de déplacement, annulables | oui |
| `metadata/corpus/rapport_inventaire.md` | synthèse, mesures d'OCR et anomalies | oui |
| `metadata/corpus/manifest_corpus.json` | un enregistrement par fichier : empreinte, pages, caractères/page, type, domaine, numéro, date, langue, décision, destination, provenance, origine OCR, conflits | non |
| `metadata/corpus/manifest_corpus.csv` | même contenu, ouvrable dans un tableur | non |
| `storage/ocr_cache/corpus_heads/` | texte reconnu, indexé par empreinte de page | non |

Les trois premières pièces sont dans le dépôt parce qu'elles ne sont **pas**
reconstituables : les PDF sont hors dépôt et déjà renommés, si bien que les
547 noms reçus n'existent plus ailleurs que dans le registre et les journaux
dont il se reconstitue. Les perdre rendrait l'identité du corpus
irrécupérable, et le prochain inventaire la redégraderait — 87 numéros et
123 dates sur un essai (voir plus bas, « le registre d'identité »). Le manifeste, lui, se déduit du corpus et du
registre, et ses 1,3 Mio sont réécrits intégralement à chaque inventaire.

Les chemins consignés dans les journaux sont relatifs à la racine du dépôt.
Ils étaient absolus jusqu'à leur versionnement : un journal portait alors le
nom de session de la machine qui avait classé, et n'était rejouable que sur
elle. Les journaux déjà écrits se convertissent :

    python scripts/corpus/organize_corpus.py --relocaliser-journaux --apply

Revenir à l'état antérieur :

    python scripts/corpus/organize_corpus.py --rollback metadata/corpus/journaux/classement_<horodatage>.json

Recalculer l'inventaire après ajout de documents :

    python scripts/corpus/inventory_corpus.py --source docs --ocr --exclude presentation
    python scripts/corpus/organize_corpus.py --apply --prune-empty

Le classement est **rejouable** : un fichier déjà à sa place est reconnu par son
empreinte et laissé tranquille, un fichier dont le type ou le domaine a changé
est redéplacé, et rien n'est jamais écrasé. Le dernier passage a redéplacé
43 fichiers et laissé 529 en place.

> **Inventaire en conteneur, classement depuis l'hôte.** Le manifeste porte le
> chemin absolu de la machine qui l'a écrit — « /app/docs » pour un inventaire
> lancé par `docker run`. `organize_corpus.py` le résout en se rabattant sur un
> chemin relatif à la racine du projet ; `--source docs` force le choix si
> besoin.

### Le registre d'identité, et pourquoi il existe

Le classement renomme chaque fichier sous une forme canonique
`type-numéro-date-intitulé.pdf`. Cette forme est **dérivée** de l'identité
reconnue, donc plus pauvre que le nom d'origine : elle ne garde du numéro que ce
qui a été lu.

Or le nom d'origine est souvent la meilleure preuve disponible. Les fichiers des
portails officiels sont nommés à la main — « Decree No. 2022_170 of 23 May 2022
to ratify the amended Framework Agreement… » — tandis que le numéro imprimé sur
l'acte scanné ressort de l'OCR en « 2 0 2 2 I 1 7 0 ».

Conséquence constatée : rejouer l'inventaire sur une arborescence **déjà
classée** faisait perdre de l'information. 87 documents ont perdu leur numéro et
123 leur date, le nom qui les portait ayant été remplacé par un slug qui ne les
portait plus. Pire, sur un décret, l'OCR avait fourni la date d'un texte *cité*
— 2020-10-02 au lieu de 2022-05-23 — que plus rien ne contredisait.

`identity_ledger.json` associe donc à l'empreinte SHA-256 le nom sous lequel le
fichier est arrivé. La clé est le contenu, non le chemin : elle survit au
renommage et au déplacement. Le premier nom vu est conservé définitivement, un
nom ultérieur étant soit le même, soit un slug. **547 noms d'origine** sont
mémorisés, reconstitués depuis les journaux de classement déjà écrits.

Son effet, mesuré sur les 277 fichiers retenus :

| | Sans registre | Avec registre |
| --- | --- | --- |
| Sans date lisible | 183 | **54** |
| Sans numéro lisible | 237 | **46** |
| Doublons détectés | 26 | **37** |

Lorsque le préambule vient de l'OCR, l'ordre des sources s'inverse : le nom
transcrit à la main l'emporte sur le tampon mal reconnu. Le désaccord n'est
jamais tranché en silence, il part dans `conflicts`.

Reconstituer le registre depuis les journaux — utile sur un corpus classé avant
son introduction :

    python scripts/corpus/identity_ledger.py

---

## 6. Ce qu'il a fallu corriger

Cinq passages d'inventaire ont été nécessaires, chacun corrigeant un défaut que
le précédent avait rendu visible. Les quatre qui comptent sont consignés ici,
parce qu'ils disent ce à quoi ce classement est exposé.

**Le préambule, et non la tête de texte.** L'identité se lit sur ce qui précède
le premier « Vu » : un acte se nomme lui-même avant de citer les autres.
Chercher dans toute la première page attribuait à un arrêté du MINADER le numéro
et la date de la première loi qu'il cite — « loi 93/015 du 22 décembre 1993 ».

**La position, et non la spécificité.** Le type est celui du *premier* mot de
type rencontré. Retenir la règle la plus spécifique faisait l'inverse : « loi »
l'emportait sur « circulaire », et les circulaires d'exécution budgétaire du
MINFI (les CIREX) étaient classées parmi les lois.

**« Constitution » doit désigner l'objet de l'acte.** Un motif large plaçait
dans `01_constitution` tout décret dont le préambule mal découpé laissait passer
« Vu la Constitution ; » — **trois des quatre fichiers du dossier**. La
conséquence dépassait le rangement : `_compute_metadata_weight` pondère le type
`constitution` à 1,0, le maximum, et ces décrets surclassaient de vraies lois
dans les résultats de recherche. Le défaut sortait du corpus pour contaminer la
pertinence.

**Les zéros significatifs d'un numéro.** La tolérance au « ° » mal reconnu
acceptait le chiffre `0` comme variante, ce qui amputait « N 000062AMINDDEVEL »
de deux zéros. Le départage se fait sur un critère vérifiable : un zéro suivi
d'un millésime et d'un séparateur est un « ° », aucun numéro d'acte ne
commençant par un zéro suivi d'une année.

Ces règles sont verrouillées par **45 tests** dans
`tests/unit/test_corpus_identity.py`, chacun documentant un cas réellement mal
classé avant correction.

---

## 7. Limites assumées

- Le type, le domaine et la date sont détectés **lexicalement**. C'est un
  classement exploitable, ce n'est pas une qualification juridique : un juriste
  doit valider les cas limites.
- **42 des 277 fichiers retenus sont typés d'après leur nom de fichier** et 11
  n'ont pas de type établi, faute de préambule lisible. Le manifeste le dit
  (`doc_type_source`), avec quatre valeurs distinctes : `texte` (224), `ocr`,
  `nom_fichier` (42), `defaut` (11).
- **288 fichiers sont identifiés depuis un texte reconnu par OCR** : leur type,
  leur numéro et leur date portent le taux d'erreur de l'OCR et ne valent pas
  une lecture dans un PDF texte. `identity_from_ocr` les marque.
- **54 fichiers retenus n'ont aucune date** et 46 aucun numéro lisible, sur 277.
  Rien n'a été inventé. Sur les scans, le numéro est un tampon ou une mention
  manuscrite que l'OCR rend en chiffres disjoints — « 2 0 2 4 / 0 1 2 » — et
  aucun motif ne peut en tirer un numéro fiable. C'est la lacune de provenance
  restante au regard de l'action **D04**, qui demande de séparer date d'accès,
  d'ingestion, de promulgation et d'application.
- **119 fichiers présentent un désaccord** entre le texte et le nom de fichier
  sur le type, le numéro ou la date. Aucun n'est arbitré en silence : la colonne
  `conflicts` du manifeste nomme la valeur retenue et celle écartée. Répartition :
  70 sur la date, 63 sur le numéro, 19 sur le type.
- Le domaine `autre` compte encore **36 fichiers retenus** : nominations,
  reconnaissances d'utilité publique, actes isolés. « autre » est un domaine
  légitime, pas un fourre-tout masqué.
- `02_loi_organique`, `11_jurisprudence` et `13_formulaire` sont **vides** : le
  corpus ne contient ni loi organique, ni décision de justice, ni formulaire.
  Les questions de jurisprudence et les démarches sur formulaire n'ont donc
  aucun support documentaire.

### Fichiers non inventoriés

| Fichier | Taille | Raison |
| --- | --- | --- |
| `docs/Conférence Annuelle 2025/*.pptx` (3) | 19,5 Mio | `python-pptx` n'est pas installé ; ces présentations MINFI contiennent des chiffres budgétaires qu'aucun manifeste ne mentionne. À convertir en PDF ou à ingérer par une chaîne dédiée. |
| `docs/ToChunks/justice.zip` | 1,25 Gio | Archive source des fichiers déplacés, redondante. Récupérable si le disque devient contraint — le budget d'essai du banc est de 15 Gio pour environ 61 Gio libres. |

---

## 8. Ce que ce corpus change pour l'évaluation

Le jeu de 26 questions porte sur **deux codes pénaux**, alors que le corpus en
compte treize domaines. Le diagnostic le dit :

    python scripts/eval/dataset_tool.py diagnose

Les domaines les mieux dotés — relations internationales (72),
décentralisation (57), finances publiques (25) — ne sont éprouvés par aucune
question. L'avertissement du plan d'action, « ne pas présenter deux codes comme
représentatifs de toute l'administration », est désormais mesurable : le corpus
couvre l'administration, le jeu de questions non.

Le corpus ne contient par ailleurs **aucun passage de justice pénale indexable
au-delà de 4 fichiers**, alors que les 26 questions n'interrogent que cela : les
mesures publiées portent sur la portion la plus mince du corpus.

Voir [`eval/GUIDE_ANNOTATION.md`](../../eval/GUIDE_ANNOTATION.md) pour la
constitution de la référence (action D01) et
[`docs/lot_L1_fiabiliser_la_mesure.md`](../lot_L1_fiabiliser_la_mesure.md) pour
l'état des métriques.
