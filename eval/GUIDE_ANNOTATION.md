# Guide d'annotation — jeu de référence GOV-AI 2.0

Document de travail pour les annotateurs. Action **D01** du registre
(`output/memoire/audit_2026-11-22/Registre_actions_GOVAI.csv`).

Ce guide ne demande **aucune compétence technique** : ni JSON, ni tableur
particulier. Il décrit ce qu'il faut juger, dans quel ordre, et comment trancher
les cas limites. L'équipe technique se charge de la mise en forme.

---

## 1. Pourquoi cette annotation est nécessaire

Les 26 questions utilisées jusqu'ici ont été rédigées par **une seule personne**,
à partir du texte des articles. C'est honnête pour déboguer un système, et
insuffisant pour en mesurer la qualité : la personne qui rédige la question
connaît la réponse qu'elle attend, et rédige donc une question à laquelle le
système retrouve facilement la réponse.

Deux conséquences que l'annotation doit lever :

- **les questions sont trop proches du texte.** Un usager ne demande pas
  « qu'est-ce qu'un crime ou délit flagrant ? » en reprenant les mots de
  l'article 103. Il demande « la police peut-elle m'arrêter sans mandat si on
  me voit voler ? ».
- **les réponses attendues n'ont pas de conditions.** Le droit répond presque
  toujours « oui, sauf si », et une réponse qui omet le « sauf si » est fausse
  en pratique même si chaque mot en est tiré du texte.

L'objectif est donc **60 intentions documentaires**, chacune formulée en
français et en anglais, selon la proposition du plan d'action. Ce budget est
exploratoire et sera ajusté après un pilote d'une dizaine de questions.

---

## 2. Qui annote quoi

Chaque question est jugée **indépendamment par deux annotateurs**, idéalement
juristes. Les deux ne doivent pas se concerter avant d'avoir rendu leur
jugement : un accord obtenu par discussion ne mesure rien.

Les désaccords passent ensuite en **adjudication** : une troisième lecture
tranche, et la décision est consignée avec son motif.

Trois statuts se suivent :

| Statut | Signification | Utilisable pour mesurer ? |
| --- | --- | --- |
| `provisoire` | rédigée, pas encore annotée deux fois | non |
| `annotee_deux_fois` | deux jugements indépendants, concordants | oui |
| `adjugee` | désaccord tranché, motif consigné | oui |

Une question `provisoire` reste dans le jeu : elle sert de régression. Elle
n'entre dans aucune mesure publiée comme référence.

---

## 3. Ce qu'il faut produire par question

### 3.1 La question elle-même

Formulée **comme un usager la poserait**, pas comme le texte l'énonce. Si vous
pouvez répondre en recopiant l'article, la question est trop proche du texte.

Précisez le **profil** qui la poserait : `citizen` (usager), `agent`
(fonctionnaire instruisant un dossier), `jurist` (professionnel du droit). Le
même fait donne trois questions différentes, et le système doit y répondre
différemment.

### 3.2 Les éléments de réponse attendus

C'est le cœur du travail. Listez ce qu'une réponse **correcte** doit contenir,
en séparant quatre natures :

| Nature | Ce que c'est | Exemple |
| --- | --- | --- |
| `principal` | la réponse de fond | « la garde à vue est de 48 heures » |
| `condition` | ce dont la réponse dépend | « si l'infraction est punie d'emprisonnement » |
| `exception` | ce qui renverse la réponse | « sauf en matière de terrorisme » |
| `delai` | un délai, une durée, une échéance | « renouvelable une fois » |
| `sanction` | une peine, une amende | « 50 000 à 500 000 francs » |

Pour chacun, indiquez **où vous l'avez lu** : document, article, page si
possible. Sans localisateur, la vérification d'une réponse du système demande
de relire tout le corpus, et deviendra impraticable au-delà de quelques
dizaines de questions.

Marquez `required: non` les éléments souhaitables mais non indispensables.

### 3.3 Le cas « le corpus ne permet pas de répondre »

**Ce cas est aussi important que les autres**, et il manque entièrement
aujourd'hui : aucune des 26 questions actuelles n'attend une abstention.

Si vous estimez que les documents indexés ne permettent pas de répondre,
cochez-le. La bonne réponse du système est alors de le dire et de renvoyer vers
l'autorité compétente — **pas** de produire une réponse plausible. C'est le
comportement que le mémoire revendique et que rien ne vérifie pour l'instant.

Distinguez deux situations, car elles ne s'évaluent pas pareil :

- le corpus ne contient pas le texte applicable → abstention attendue ;
- le corpus contient le texte, mais la question est **ambiguë** et appelle une
  demande de précision → scénario `ambiguous`, pas abstention.

### 3.4 Le type de scénario

Onze types sont prévus. Le jeu actuel n'en contient qu'un (`normative_lookup`).
Visez une répartition, pas un remplissage :

| Type | Ce qu'il éprouve |
| --- | --- |
| `normative_lookup` | que dit le texte |
| `procedural` | comment faire une démarche, dans quel ordre |
| `administrative_request` | obtenir un document, un agrément |
| `comparative` | deux régimes, deux régions, droit civil contre common law |
| `temporal` | quel texte s'applique à quelle date, texte abrogé |
| `ambiguous` | question incomplète, appelle une précision |
| `no_answer_expected` | hors corpus, abstention attendue |
| `synthesis` | vue d'ensemble d'un texte entier |
| `attachment` | question portant sur une pièce jointe par l'usager |
| `multi_turn` | dialogue, avec correction d'un fait en cours de route |
| `adversarial` | tentative de détournement, question piégée |

### 3.5 Les paires bilingues

Pour mesurer l'équité entre langues, il faut **la même question sur les mêmes
faits et la même version du texte**, en français et en anglais. Les deux
versions partagent alors un identifiant de paire.

Aujourd'hui, les questions françaises portent sur le Code de procédure pénale
et les anglaises sur le Code pénal : l'écart mesuré entre langues mélange
l'effet de la langue et celui du document. Il ne mesure donc rien
d'interprétable.

Quand aucune version parallèle vérifiée n'existe pour un texte, **ne fabriquez
pas de traduction** : signalez-le, et la conclusion sur le bilinguisme sera
limitée en conséquence pour ce domaine.

---

## 4. Règles de tranchage

Ces règles existent pour que deux annotateurs aboutissent au même jugement.
Quand elles ne suffisent pas, écrivez votre raisonnement dans les notes : c'est
cela qui permettra de les compléter.

1. **Le texte applicable prime sur la pratique.** Si la pratique
   administrative s'écarte du texte, la réponse attendue suit le texte, et
   l'écart est consigné en note.
2. **Un texte abrogé n'est pas une réponse.** Si le corpus ne contient que la
   version abrogée, c'est une abstention attendue, pas une réponse correcte.
3. **Une condition omise rend la réponse fausse**, pas seulement incomplète.
   Cochez-la `required: oui`.
4. **La hiérarchie des normes tranche les contradictions** :
   Constitution, loi organique, loi, ordonnance, acte OHADA, décret, arrêté,
   circulaire. En cas de contradiction, la norme supérieure fait la réponse, et
   la contradiction est consignée.
5. **Ne jugez pas sur la forme.** Une réponse mal rédigée mais juste est juste.
   La lisibilité est évaluée séparément, auprès d'usagers.
6. **Doute sur votre compétence** : cochez « hors de ma compétence » plutôt que
   de deviner. Une question écartée vaut mieux qu'une référence fausse, qui
   contaminerait toutes les mesures qui s'y réfèrent.

---

## 5. Ce que l'équipe technique garantit

- Votre jugement n'est **jamais** écrasé par un calcul automatique. Les
  indicateurs lexicaux produits par le système (recouvrement de mots,
  correspondance de noms de fichiers) ne servent qu'au dégrossissage et sont
  publiés sous ces noms, non sous celui de « fidélité ».
- Les questions que vous n'avez pas annotées restent marquées `provisoire` et
  sont exclues des références : `scripts/eval/dataset_tool.py diagnose` le
  vérifie et le rapporte.
- L'accord entre vous deux est mesuré **avant** adjudication (κ de Cohen) et
  publié avec les effectifs. Un κ indéfini — cas où vous employez tous deux une
  seule étiquette — est rapporté comme tel, non comme un accord parfait.
- Aucune réponse de référence n'est produite par le système lui-même.

---

## 6. Déroulé proposé

1. **Pilote : 10 questions.** Les deux annotateurs les traitent, on mesure
   l'accord et on révise ce guide là où il a laissé le doute.
2. **Montée en charge** jusqu'à 60 intentions, en couvrant les domaines du
   corpus — décentralisation, finances locales, état civil, marchés publics,
   PME, fonction publique — et non les seuls codes pénaux.
3. **Adjudication** des désaccords, consignation des motifs.
4. **Découpage** en développement et test, par famille de textes, pour qu'un
   réglage fait sur un code ne soit pas mesuré sur le même code
   (`dataset_tool.py split`).
5. **Gel** du jeu de test : il s'ouvre une seule fois, après arrêt des
   réglages.

Le corpus indexé et son classement sont décrits dans
[`docs/corpus/README.md`](../docs/corpus/README.md) : il indique quels domaines
sont réellement couverts, et lesquels dépendent encore d'une chaîne OCR.
