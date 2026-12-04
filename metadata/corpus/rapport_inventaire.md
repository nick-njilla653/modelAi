# Inventaire du corpus documentaire

- Source : `/app/docs`
- Établi le : 2026-11-23T07:53:13.107984+00:00
- Fichiers lus : 572
- Volume total : 2.54 Gio

Ce rapport décrit les fichiers ; il ne les déplace pas. Le classement est
exécuté par `scripts/corpus/organize_corpus.py`, qui lit le même manifeste.

## Décisions

| Décision | Fichiers | Signification |
| --- | --- | --- |
| retenu | 277 | texte extractible : indexable en l'état |
| a_ocriser | 258 | scan présumé : OCR requis avant indexation |
| doublon | 37 | même contenu ou même acte qu'un fichier retenu |

Volume retenu pour indexation : 0.62 Gio sur 4542 pages.

## Répartition des fichiers retenus

### Par type d'acte

| Type | Fichiers |
| --- | --- |
| decret | 161 |
| loi | 48 |
| arrete | 28 |
| convention_internationale | 13 |
| autre | 11 |
| circulaire | 6 |
| note_de_service | 3 |
| ordonnance | 2 |
| acte_ohada | 2 |
| guide_procedure | 2 |
| constitution | 1 |

### Par domaine

| Domaine | Fichiers |
| --- | --- |
| relations_internationales | 72 |
| decentralisation | 57 |
| autre | 36 |
| finances_publiques | 25 |
| sante_social_education | 23 |
| amenagement_environnement | 18 |
| electoral_institutionnel | 14 |
| numerique_telecoms | 9 |
| transport_aviation | 7 |
| pme_investissement | 6 |
| fonction_publique | 5 |
| justice_penal | 4 |
| etat_civil | 1 |

### Par langue

| Langue | Fichiers |
| --- | --- |
| fr-en | 128 |
| fr | 110 |
| en | 39 |

## Reconnaissance de caractères (action I04)

- Documents passés à l'OCR : 288
- Dont texte exploitable pour le classement : 288
- Dont inexploitables : 0
- Pages reconnues : 767 (dont 767 servies par le cache)

> Confiance moyenne rapportée par Tesseract, indicateur d'exploitabilité. Ce n'est pas un taux d'erreur : CER et WER exigent une transcription de référence, à établir sur un lot stratifié (action I04).


## Fichiers non inventoriés

Rencontrés dans l'arborescence source, non lus par cet outil. Listés pour
qu'aucun ne disparaisse du périmètre sans décision explicite.

| Fichier | Taille | Raison |
| --- | --- | --- |
| `Conférence Annuelle 2025/DGI EXPOSE CONFERENCE ANNUELLE 2025.pptx` | 17.6 Mio | présentation : python-pptx n'est pas installé, le contenu n'a pas été lu. À convertir en PDF ou à ingérer par une chaîne dédiée. |
| `Conférence Annuelle 2025/Exposé sur AIGLEs à la CONF ANNUELLE 2025.pptx` | 0.2 Mio | présentation : python-pptx n'est pas installé, le contenu n'a pas été lu. À convertir en PDF ou à ingérer par une chaîne dédiée. |
| `Conférence Annuelle 2025/REFORME COMPTABLE PRESENTATION DCP CONFERENCE ANNUELLE MINFI 2025.pptx` | 1.7 Mio | présentation : python-pptx n'est pas installé, le contenu n'a pas été lu. À convertir en PDF ou à ingérer par une chaîne dédiée. |
| `ToChunks/justice.zip` | 1277.5 Mio | archive : à extraire avant inventaire, ou redondante avec les fichiers déjà classés |
| `banc_de_mesure.md` | 0.0 Mio | format non pris en charge par cet inventaire |
| `corpus/README.md` | 0.0 Mio | format non pris en charge par cet inventaire |
| `lot_L1_fiabiliser_la_mesure.md` | 0.0 Mio | format non pris en charge par cet inventaire |

## Limites de cet inventaire

- 53 fichiers retenus sont classés d'après leur nom
  de fichier, faute de texte extractible en tête. Leur type reste à confirmer.
- 288 fichiers sont identifiés depuis un texte reconnu par OCR :
  leur type, numéro et date portent le taux d'erreur de l'OCR et ne valent pas
  une lecture dans un PDF texte.
- 119 fichiers présentent un désaccord entre le nom et le contenu ;
  la colonne `conflicts` du manifeste les liste, aucun n'a été arbitré en silence.
- La détection de type, de domaine et de date est lexicale. Elle propose un
  classement exploitable, elle ne vaut pas qualification juridique.
- Les scans n'ont pas été OCRisés ici : leur contenu reste inconnu du manifeste,
  et leur classement ne repose que sur leur nom.

## Anomalies à traiter

### Désaccords nom / contenu

- `corpus/01_constitution/relations_internationales/constitution-2022310-2009-12-16-republic-of-cameroon-peace-work-fatherland-1-t-ri-t-v-i-l-1-i-1-j-1-1-fr-en.pdf` — date : texte=2009-12-16 nom=2022-07-19 (retenue : 2009-12-16)
- `corpus/03_loi/autre/loi-90-53-1990-12-19-republic-of-cameroon-peace-work-fatherland-2-0-2-1-i-0-2-2-1-6-0-ec-20-en.pdf` — numéro : texte=90/53 nom=2021022 (retenu : 90/53); date : texte=1990-12-19 nom=2021-12-16 (retenue : 1990-12-19)
- `corpus/03_loi/justice_penal/loi-2016-7-2016-07-12-republic-of-cam-eroon-peace-work-fatherlano-presidence-de-la-r-epuiili-en.pdf` — numéro : texte=2016/7 nom=2019020 (retenu : 2016/7); date : texte=2016-07-12 nom=2019-12-24 (retenue : 2016-07-12)
- `corpus/04_ordonnance/pme_investissement/ordonnance-74-2-1974-07-06-fixant-le-regime-domanial-modifiee-et-pletee-par-l-ordonnance-n077-2-d.pdf` — type: texte=ordonnance nom=decret; numéro : texte=74/2 nom=20175006 (retenu : 74/2); date : texte=1974-07-06 nom=2017-05-02 (retenue : 1974-07-06)
- `corpus/05_acte_ohada/relations_internationales/acte-ohada-2019-262-2004-04-05-on-the-implementation-of-the-ohada-accounting-system-and-the-statistic-fr-en.pdf` — numéro : texte=2019/262 nom=2025076 (retenu : 2019/262)
- `corpus/06_convention/numerique_telecoms/convention-internationale-69870-cm-2022-12-23-republic-of-cameroon-peace-work-fatherland-2-0-r-degree-no-2-j-2-2-4-o-fr-en.pdf` — type: texte=convention_internationale nom=decret; numéro : texte=69870-CM nom=2023224 (retenu : 69870-CM); date : texte=2022-12-23 nom=2023-04-27 (retenue : 2022-12-23)
- `corpus/06_convention/relations_internationales/convention-internationale-2019583-2019-10-31-on-the-values-and-principles-of-decentralization-local-governance-and-fr-en.pdf` — type: texte=convention_internationale nom=decret
- `corpus/06_convention/relations_internationales/convention-internationale-202002-2019-01-06-on-the-rights-of-the-chifd-on-the-sale-of-children-child-prostitution-fr-en.pdf` — type: texte=convention_internationale nom=decret
- `corpus/06_convention/relations_internationales/convention-internationale-2023029-2023-01-17-republic-of-cameroon-peace-work-fatherland-2d231a29-dec-ree-no-of-1-7-fr-en.pdf` — type: texte=convention_internationale nom=decret
- `corpus/06_convention/relations_internationales/convention-internationale-2023078-2019-12-18-republic-of-cameroon-peace-work-fatherland-2023101-decreeno-8-of-o-6-f-fr-en.pdf` — type: texte=convention_internationale nom=decret; date : texte=2019-12-18 nom=2023-02-06 (retenue : 2019-12-18)
- `corpus/06_convention/relations_internationales/convention-internationale-2023579-2022-04-12-republic-of-cameroon-peace-work-fatherland-de-cree-no-7-0-2-1-5-7-g-of-fr-en.pdf` — type: texte=convention_internationale nom=decret; date : texte=2022-04-12 nom=2023-12-29 (retenue : 2022-04-12)
- `corpus/06_convention/relations_internationales/convention-internationale-2023581-2023-07-27-on-the-reciprocal-exemption-from-visa-requirements-for-holders-of-dipl-fr-en.pdf` — type: texte=convention_internationale nom=decret; date : texte=2023-07-27 nom=2023-12-29 (retenue : 2023-07-27)
- `corpus/06_convention/relations_internationales/convention-internationale-2024-04-03-republic-of-cameroon-peace-work-fa-ti-ier-land-0-2-4-1-0-3-d-n-of-ecre-fr-en.pdf` — type: texte=convention_internationale nom=decret
- `corpus/06_convention/relations_internationales/convention-internationale-2024-04-03-republic-of-caml-roon-peace-wori-fatherl-and-to-ratify-the-loan-agreem-fr-en.pdf` — type: texte=convention_internationale nom=decret
- `corpus/06_convention/relations_internationales/convention-internationale-2100150043404-2023-06-06-republic-of-cameroon-peace-work-fa-th-erland-2-0-2-3-3-5-9-2-8-auut-20-fr-en.pdf` — type: texte=convention_internationale nom=decret; numéro : texte=2100150043404 nom=2023369 (retenu : 2100150043404); date : texte=2023-06-06 nom=2023-08-28 (retenue : 2023-06-06)
- `corpus/07_decret/amenagement_environnement/decret-043734-wouri-republique-du-cameroun-paix-travail-patrie-11-decret-nol-1-1-3-nov-2d1.pdf` — numéro : texte=043734/WOURI nom=201711322 (retenu : 043734/WOURI)
- `corpus/07_decret/amenagement_environnement/decret-20178819pm-2017-08-01-portant-creation-organisation-et-fonctionnement-du-bakassi-peninsula-d.pdf` — date : texte=2017-08-01 nom=2017-08-21 (retenue : 2017-08-01)
- `corpus/07_decret/amenagement_environnement/decret-90-023-1995-08-23-republique-dv-cameroun-faix-travail-patrie-95-531-2-3-adu-1995-decret.pdf` — numéro : texte=90/023 nom=95531 (retenu : 90/023)
- `corpus/07_decret/autre/decret-2011-020-2021-08-20-on-the-special-rules-and-regulations-of-the-corps-of-court-registrars-fr-en.pdf` — numéro : texte=2011/020 nom=2021442 (retenu : 2011/020)
- `corpus/07_decret/autre/decret-2019-008-2023-05-04-to-institute-the-petroleum-code-the-president-of-t-he-republic-mindful-fr-en.pdf` — numéro : texte=2019/008 nom=2023232 (retenu : 2019/008)
- `corpus/07_decret/autre/decret-202003-2000-05-18-republic-of-cameroon-peace-work-fa-th-erland-decree-no-2-0-2-0-0-0-3-o-fr-en.pdf` — date : texte=2000-05-18 nom=2019-01-06 (retenue : 2000-05-18)
- `corpus/07_decret/autre/decret-2020397-2007-10-26-on-the-conservation-of-gorillas-and-their-habitats-adopted-in-paris-fr-fr-en.pdf` — date : texte=2007-10-26 nom=2020-07-27 (retenue : 2007-10-26)
- `corpus/07_decret/autre/decret-2021750-1997-11-06-on-the-establishment-of-the-international-network-for-bamboo-and-ratta-fr-en.pdf` — date : texte=1997-11-06 nom=2021-12-28 (retenue : 1997-11-06)
- `corpus/07_decret/autre/decret-2022168-2012-11-23-republic-of-cameroon-peace-work-fatherland-decree-no-j-l-1-1-2-3-ma-1-fr-en.pdf` — date : texte=2012-11-23 nom=2022-05-23 (retenue : 2012-11-23)
- `corpus/07_decret/autre/decret-2022169-2001-11-23-republic-of-cameroon-peace-work-fatherland-decree-no-0-2-l-l-6-g-of-2-fr-en.pdf` — date : texte=2001-11-23 nom=2022-05-23 (retenue : 2001-11-23)
- `corpus/07_decret/autre/decret-2023-0850-dec-2023-republic-of-cameroon-peace-work-fatherland-decree-no-2023-085-fr-en.pdf` — numéro : texte=2023/0850 nom=202308500 (retenu : 2023/0850)
- `corpus/07_decret/autre/decret-2023028-2007-05-28-republic-of-cameroon-peace-work-fatherland-decree-no-2-d-2-3-a-2-8-of-fr-en.pdf` — date : texte=2007-05-28 nom=2023-01-17 (retenue : 2007-05-28)
- `corpus/07_decret/decentralisation/decret-02-fixant-les-modalites-d-ouverture-d-organisation-et-de-fonctionnement-d.pdf` — numéro : texte=02 nom=20170039 (retenu : 02)
- `corpus/07_decret/decentralisation/decret-02011117311pm-2018-05-09-completant-certaines-dispositions-du-decret-0-v0-t-v-f-0-n02011117311p.pdf` — numéro : texte=02011117311PM nom=20183633 (retenu : 02011117311PM)
- `corpus/07_decret/decentralisation/decret-1023-132-2023-02-10-to-lay-down-conditions-governing-the-exercise-of-some-powers-devolved-fr-en.pdf` — numéro : texte=1023/132 nom=2023132 (retenu : 1023/132)
- `corpus/07_decret/decentralisation/decret-2013-333-2013-09-13-modifiant-et-completant-certaines-dispositions-du-decret-n-2013-333-du.pdf` — numéro : texte=2013/333 nom=2017349 (retenu : 2013/333); date : texte=2013-09-13 nom=2017-07-06 (retenue : 2013-09-13)
- `corpus/07_decret/decentralisation/decret-202306006-2023-08-01-portant-transformation-des-etablissements-scolaires-d-enseignement-sec.pdf` — date : texte=2023-08-01 nom=2023-08-31 (retenue : 2023-08-01)
- `corpus/07_decret/decentralisation/decret-6643-cm-2021-05-02-republic-of-cameroon-peace-work-fatherland-decree-no-2-0-2-l-2-8-5-of-fr-en.pdf` — numéro : texte=6643-CM nom=2021285 (retenu : 6643-CM); date : texte=2021-05-02 nom=2021-05-12 (retenue : 2021-05-02)
- `corpus/07_decret/electoral_institutionnel/decret-2023387-2023-08-00-republic-of-cameroon-peace-work-fatherland-decree-no-2-o-2-8-7-of-3-0-fr-en.pdf` — date : texte=2023-08-00 nom=2023-08-30 (retenue : 2023-08-00)
- `corpus/07_decret/fonction_publique/decret-020-2013-01-04-modifiant-et-completant-certaines-dispositions-du-decret-n-2013-002-du.pdf` — numéro : texte=020 nom=2017308 (retenu : 020); date : texte=2013-01-04 nom=2017-06-27 (retenue : 2013-01-04)
- `corpus/07_decret/numerique_telecoms/decret-2015-012-2015-07-16-precisant-les-modalites-d-pplication-de-la-loi-n-2015-012-du-16-juille.pdf` — numéro : texte=2015/012 nom=20192300 (retenu : 2015/012); date : texte=2015-07-16 nom=2019-07-18 (retenue : 2015-07-16)
- `corpus/07_decret/relations_internationales/decret-1027for-2023-11-08-republic-of-cameroon-2023-502-decree-no-of-peace-work-fatherland-0-8-n-fr-en.pdf` — numéro : texte=1027FOR nom=2023502 (retenu : 1027FOR)
- `corpus/07_decret/relations_internationales/decret-1027for-2023-11-10-republic-of-cameroon-peace-work-fatherland-decree-no-c-2-0-2-3-5-0-6-o-fr-en.pdf` — numéro : texte=1027FOR nom=2023506 (retenu : 1027FOR)
- `corpus/07_decret/relations_internationales/decret-12-2015-12-14-repu-buc-of-cameroon-peace-work-fath-erland-decree-no-12-0-l-9-5-b-4-o-fr-en.pdf` — numéro : texte=12 nom=2019584 (retenu : 12); date : texte=2015-12-14 nom=2019-10-31 (retenue : 2015-12-14)
- `corpus/07_decret/relations_internationales/decret-12-2016-10-16-republic-of-cameroon-peace-work-fatherlano-decree-no-12-0-1-9-1-5-8-2-fr-en.pdf` — numéro : texte=12 nom=2019582 (retenu : 12); date : texte=2016-10-16 nom=2019-10-31 (retenue : 2016-10-16)
- … et 79 autres (voir le manifeste)

### Actes retenus sans date lisible

54 fichiers. Aucune date n'a été inventée ; la provenance
temporelle devra être saisie à la main ou retrouvée à la source.

- `corpus/03_loi/autre/loi-republique-du-cameroun-paix-travail-patrie-loi-n-l-q-i-9-j-o-2-1-du-2.pdf`
- `corpus/03_loi/decentralisation/loi-portant-code-general-des-collectivites-territoriales-decentralisees-le.pdf`
- `corpus/03_loi/decentralisation/loi-portant-promotion-cameroun-des-langues-officielles-au-le-parlement-a-d-fr-en.pdf`
- `corpus/03_loi/finances_publiques/loi-on-the-nation-s-economic-social-and-financial-situation-and-prospects-en.pdf`
- `corpus/03_loi/finances_publiques/loi-republique-du-cameroun-paix-travail-patrie-loi-de-finances-2025-rappor.pdf`
- `corpus/03_loi/justice_penal/loi-2019007-republic-of-cameroon-peace-work-fat-erl-a-n-d-law-n-2-0-1-6-0-0-1-of-1-en.pdf`
- `corpus/03_loi/transport_aviation/loi-2011013-portant-repression-des-infractions-relatives-a-la-surete-de-l-aviation.pdf`
- `corpus/05_acte_ohada/pme_investissement/acte-ohada-chapitre-preliminaire-champ-d-application-livre-i-statut-du-commercant-fr-en.pdf`
- `corpus/06_convention/relations_internationales/convention-internationale-c-o-n-v-e-n-t-i-o-n-d-e-s-n-a-t-i-o-n-s-u-n-i-e-s-c-o-n-t-r-e-l-e-t-r.pdf`
- `corpus/06_convention/relations_internationales/convention-internationale-convention-de-l-union-africaine-sur-la-prevention-et-la-lutte-contre-l.pdf`
- `corpus/07_decret/amenagement_environnement/decret-043734-wouri-republique-du-cameroun-paix-travail-patrie-11-decret-nol-1-1-3-nov-2d1.pdf`
- `corpus/07_decret/amenagement_environnement/decret-201711324-portant-affectation-au-ministere-des-transports-d-une-dependance-du-do.pdf`
- `corpus/07_decret/amenagement_environnement/decret-202400176-fixant-les-modalites-de-gestion-de-l-eau-utilsee-a-des-fins-agricoles.pdf`
- `corpus/07_decret/amenagement_environnement/decret-7497-koung-khi-republique-du-cameroun-paix-travail-patrie-services-du-premi-r-inistrf.pdf`
- `corpus/07_decret/autre/decret-2016478-portant-reoonnaissance-d-utilite-publique-d-une-association.pdf`
- `corpus/07_decret/autre/decret-20180533-republique-du-cameroun-paix-travail-patrie-a-5-3-decret-n-2-0-si-pm-du.pdf`
- `corpus/07_decret/autre/decret-2023-0850-dec-2023-republic-of-cameroon-peace-work-fatherland-decree-no-2023-085-fr-en.pdf`
- `corpus/07_decret/decentralisation/decret-02-fixant-les-modalites-d-ouverture-d-organisation-et-de-fonctionnement-d.pdf`
- `corpus/07_decret/decentralisation/decret-1-1-decret-n-1-ipm-du-o-repuslique-du-cameroun-paix-travail-patrie.pdf`
- `corpus/07_decret/decentralisation/decret-2017350-portant-changement-de-denomination-de.pdf`
- `corpus/07_decret/decentralisation/decret-20203191-portant-relevement-de-l-age-de-depart-a-la-retraite-du-personnel-medic.pdf`
- `corpus/07_decret/decentralisation/decret-20206635pm-portant-organisation-et-fonctionnement-du-comite-national-des-finances.pdf`
- `corpus/07_decret/decentralisation/decret-decentralisation-un-texte-reglementaire-pour-encadrer-le-fonctionnemen-fr-en.pdf`
- `corpus/07_decret/decentralisation/decret-fixant-les-modalites-d-exercice-de-certaines-competences-transferees-p.pdf`
- `corpus/07_decret/decentralisation/decret-portant-organisation-et-fonctionnement-du-comite-interministeriel-des.pdf`
- `corpus/07_decret/decentralisation/decret-republique-du-cameroun-paix-ravait-patrie-1-i-i-j-co-1-1-1-decret-n-pm.pdf`
- `corpus/07_decret/decentralisation/decret-republique-du-cameroun-paix-travail-patrie-presidence-de-la-republique.pdf`
- `corpus/07_decret/finances_publiques/decret-20180002-portant-organisation-du-ministere-des-marches-publics-2.pdf`
- `corpus/07_decret/finances_publiques/decret-20184992-fixant-les-regles-regissant-le-processus-de-maturation-des-projets-d-i-fr-en.pdf`
- `corpus/07_decret/finances_publiques/decret-20228001-fixant-le-cadre-ge-eral-des-operations-financieres-de-l-etat-et-des-au.pdf`
- … et 24 autres

