"""
GOV-AI 2.0 — Jeux de questions : schéma, validation, découpage, couverture.

Registre d'actions : **D01** (référence indépendante), **D02** (bilinguisme),
**D03** (élargir les scénarios), **D05** (éviter les fuites entre
entraînement et test).

## Ce que le jeu actuel ne permet pas de conclure

Les 26 questions du 17 septembre reposent sur **deux documents** : le Code de
procédure pénale pour les 15 questions françaises, le Code pénal anglais pour
les 11 anglaises. Trois conséquences, toutes mesurables sur le jeu lui-même et
rapportées par `diagnose` :

1. **L'ISB ne mesure pas ce qu'il prétend.** Les questions FR et EN ne portent
   ni sur les mêmes faits ni sur les mêmes textes : l'écart observé entre
   langues confond l'effet de la langue et celui du document. L'action D02
   exige des « paires sur mêmes faits et mêmes versions », ce que le schéma
   introduit ici (`bilingual_pair_id`) et que `bilingual_conditions` vérifie.
2. **Deux codes pénaux ne représentent pas l'administration.** Le plan le dit
   en ces termes. Tous les domaines du corpus — décentralisation, finances
   locales, état civil, marchés publics — sont absents du jeu.
3. **Aucun profil autre que citoyen**, aucun scénario d'absence de réponse, de
   temporalité ni d'ambiguïté : le système n'est jamais mis en situation de
   devoir s'abstenir, alors que l'abstention est l'un des comportements que le
   mémoire revendique.

## Ce que ce module fait, et ce qu'il ne peut pas faire

Il fournit le schéma, la validation, le découpage sans fuite, et les rapports
de couverture. Il **ne produit pas de réponses de référence** : qualifier
juridiquement une réponse, avec ses conditions et ses exceptions, demande deux
annotateurs compétents puis une adjudication (D01). Toute question créée sans
cette qualification porte `status: "provisoire"` et `validate` refuse de la
compter comme référence.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA_VERSION = 3


class Split(str, Enum):
    """
    Partition d'une question.

    `regression` est distincte de `test` : les 26 questions d'origine ont servi
    à régler le système et ne peuvent plus servir à l'évaluer. Le plan les
    conserve « comme régression », c'est-à-dire pour détecter une perte, non
    pour mesurer une performance.
    """
    REGRESSION = "regression"
    DEVELOPMENT = "development"
    TEST = "test"
    UNASSIGNED = "unassigned"


class ScenarioType(str, Enum):
    """
    Types de scénarios attendus par l'action D03.

    Le jeu actuel ne contient que `normative_lookup` : toutes ses questions
    demandent ce que dit un article. Les autres types ne sont pas des variantes
    cosmétiques — ils éprouvent des comportements distincts du système, et
    `no_answer_expected` en particulier éprouve celui que rien ne vérifie
    aujourd'hui.
    """
    NORMATIVE_LOOKUP = "normative_lookup"
    PROCEDURAL = "procedural"
    ADMINISTRATIVE_REQUEST = "administrative_request"
    COMPARATIVE = "comparative"
    TEMPORAL = "temporal"
    AMBIGUOUS = "ambiguous"
    NO_ANSWER_EXPECTED = "no_answer_expected"
    SYNTHESIS = "synthesis"
    ATTACHMENT = "attachment"
    MULTI_TURN = "multi_turn"
    ADVERSARIAL = "adversarial"


class AnnotationStatus(str, Enum):
    """
    Degré de validation d'une question.

    `provisoire` est le défaut : une question n'est une référence qu'après
    double annotation indépendante et adjudication des désaccords. Laisser le
    défaut à « validé » rendrait invisible la seule chose qui compte ici.
    """
    PROVISIONAL = "provisoire"
    SINGLE_ANNOTATED = "annotee_une_fois"
    DOUBLE_ANNOTATED = "annotee_deux_fois"
    ADJUDICATED = "adjugee"


@dataclass
class AnswerElement:
    """
    Un élément attendu dans la réponse, avec son localisateur.

    Les trois natures sont distinguées parce que les perdre n'a pas le même
    effet : omettre une **condition** ou une **exception** rend la réponse
    fausse en pratique même si tout le reste est juste, tandis qu'omettre un
    élément principal la rend incomplète. Le plan demande de « compter
    contradictions et conditions perdues séparément ».
    """
    text: str
    #: « principal », « condition », « exception », « delai », « sanction »
    nature: str = "principal"
    #: Document et article d'où l'élément est tiré, pour qu'une réponse puisse
    #: être vérifiée sans relire tout le corpus.
    source: str = ""
    article: str = ""
    page: Optional[int] = None
    #: Vrai si l'élément doit obligatoirement figurer dans une réponse correcte.
    required: bool = True


@dataclass
class Annotation:
    """Jugement d'un annotateur sur une question."""
    annotator: str
    #: Les éléments que cet annotateur estime attendus.
    answer_elements: list[AnswerElement] = field(default_factory=list)
    relevant_articles: list[str] = field(default_factory=list)
    #: Vrai si l'annotateur estime que le corpus ne permet pas de répondre.
    unanswerable: bool = False
    notes: str = ""


@dataclass
class QuestionRecord:
    """Une question du jeu d'évaluation, schéma v3."""
    id: str
    query: str
    language: str
    profile: str = "citizen"
    domain: str = ""
    scenario_type: str = ScenarioType.NORMATIVE_LOOKUP.value
    #: « facile », « moyenne », « difficile » — déclarée à la conception, non
    #: déduite des résultats du système : une difficulté lue dans les scores
    #: rendrait toute comparaison circulaire.
    difficulty: str = "moyenne"

    #: D02 — identifiant commun aux versions FR et EN d'une même question.
    #: Deux questions qui le partagent doivent porter sur les mêmes faits et
    #: les mêmes versions de texte.
    bilingual_pair_id: Optional[str] = None

    #: D05 — partition. Voir `assign_splits`.
    split: str = Split.UNASSIGNED.value

    relevant_articles: list[str] = field(default_factory=list)
    relevant_chunk_ids: list[str] = field(default_factory=list)
    relevant_sources: list[str] = field(default_factory=list)
    #: Conservé du schéma v2 : indicateur lexical bon marché, non une référence.
    gold_answer_keywords: list[str] = field(default_factory=list)

    #: D01 — réponse de référence après adjudication.
    answer_elements: list[AnswerElement] = field(default_factory=list)
    annotations: list[Annotation] = field(default_factory=list)
    status: str = AnnotationStatus.PROVISIONAL.value
    #: Vrai lorsque la réponse attendue est « le corpus ne permet pas de
    #: répondre ». Un tel cas évalue l'abstention, et sa réussite se mesure à
    #: l'inverse des autres.
    expect_abstention: bool = False

    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def is_reference(self) -> bool:
        """Utilisable comme référence : adjugée, ou doublement annotée."""
        return self.status in {
            AnnotationStatus.ADJUDICATED.value,
            AnnotationStatus.DOUBLE_ANNOTATED.value,
        }


# ── Chargement / écriture ─────────────────────────────────────────────────────

def load_dataset(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return data.get("metadata", {}), data.get("queries", [])
    return {}, list(data)


def save_dataset(path: Path, metadata: dict[str, Any], queries: list[dict[str, Any]]) -> None:
    metadata = dict(metadata)
    metadata["schema_version"] = SCHEMA_VERSION
    metadata["num_queries"] = len(queries)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"metadata": metadata, "queries": queries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def migrate_to_v3(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Porte un jeu v2 vers le schéma v3 sans rien inventer.

    Les champs nouveaux reçoivent des valeurs neutres, et le statut passe à
    `provisoire` : les 26 questions ont été rédigées par une seule personne à
    partir du texte des articles, ce qui ne satisfait pas la double annotation
    exigée par D01. Les marquer validées serait l'erreur que ce lot corrige.
    """
    migrated: list[dict[str, Any]] = []
    for item in queries:
        record = QuestionRecord(
            id=item.get("id", ""),
            query=item.get("query", ""),
            language=item.get("language", "fr"),
            profile=item.get("profile", "citizen"),
            domain=item.get("domain", ""),
            scenario_type=ScenarioType.NORMATIVE_LOOKUP.value,
            relevant_articles=list(item.get("relevant_articles") or []),
            relevant_chunk_ids=list(item.get("relevant_chunk_ids") or []),
            relevant_sources=list(item.get("relevant_sources") or []),
            gold_answer_keywords=list(item.get("gold_answer_keywords") or []),
            # Conservées comme jeu de régression, conformément au plan : elles
            # ont servi au réglage et ne peuvent plus mesurer une performance.
            split=Split.REGRESSION.value,
            status=AnnotationStatus.PROVISIONAL.value,
            provenance={
                "origine": "jeu v2 du 17 septembre 2026",
                "methode": "questions rédigées à partir du texte des articles, annotateur unique",
                "limite": (
                    "annotateur unique, non juriste déclaré : statut provisoire "
                    "jusqu'à double annotation et adjudication (D01)"
                ),
            },
        )
        migrated.append(record.to_dict())
    return migrated


# ── D05 · découpage sans fuite ────────────────────────────────────────────────

def document_family(source: str) -> str:
    """
    Famille de textes d'une source.

    La fuite à éviter ne se joue pas au niveau de la question mais du
    **document** : régler un seuil sur des questions tirées du Code de
    procédure pénale puis évaluer sur d'autres questions du même code mesure la
    mémorisation de ce code, non la capacité à traiter un texte nouveau. Les
    familles sont donc l'unité de découpage.
    """
    folded = (source or "").lower()
    if "procédure pénale" in folded or "procedure penale" in folded or "criminal procedure" in folded:
        return "procedure_penale"
    if "pénal" in folded or "penal" in folded:
        return "code_penal"
    if "ohada" in folded:
        return "ohada"
    if "constitution" in folded:
        return "constitution"
    if "fiscalité" in folded or "taxation" in folded or "fiscal" in folded:
        return "fiscalite"
    if "état civil" in folded or "etat civil" in folded or "civil registration" in folded:
        return "etat_civil"
    if "collectivités" in folded or "ctd" in folded or "decentralis" in folded:
        return "decentralisation"
    return folded.split("(")[0].strip()[:40] or "inconnue"


def assign_splits(
    queries: list[dict[str, Any]],
    development_ratio: float = 0.5,
    seed: int = 20261122,
    keep_regression: bool = True,
) -> dict[str, Any]:
    """
    Répartit les questions en développement et test, **par famille de textes**.

    Une famille entière va d'un côté ou de l'autre : c'est la seule façon
    d'empêcher qu'un réglage fait sur un document se mesure sur le même
    document. Le prix est une granularité grossière — avec deux familles
    seulement, le découpage est quasi déterminé — et c'est précisément ce que
    le rapport doit faire apparaître plutôt que masquer.

    Les questions déjà marquées `regression` sont laissées en place quand
    `keep_regression` : elles ne rejoignent ni le développement ni le test.
    """
    pending: list[dict[str, Any]] = []
    untouched = 0
    for item in queries:
        if keep_regression and item.get("split") == Split.REGRESSION.value:
            untouched += 1
            continue
        pending.append(item)

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pending:
        sources = item.get("relevant_sources") or []
        family = document_family(sources[0]) if sources else "inconnue"
        by_family[family].append(item)

    families = sorted(by_family)
    generator = random.Random(seed)
    generator.shuffle(families)

    target = development_ratio * len(pending)
    development: set[str] = set()
    assigned = 0
    for family in families:
        if assigned < target:
            development.add(family)
            assigned += len(by_family[family])

    for family, items in by_family.items():
        split = Split.DEVELOPMENT.value if family in development else Split.TEST.value
        for item in items:
            item["split"] = split

    counts = Counter(item.get("split", Split.UNASSIGNED.value) for item in queries)
    return {
        "splits": dict(counts),
        "familles_developpement": sorted(development),
        "familles_test": sorted(set(families) - development),
        "questions_regression_conservees": untouched,
        "seed": seed,
        "unite_de_decoupage": "famille de textes (document), non question",
        "avertissement": (
            f"{len(families)} famille(s) de textes disponible(s). Un découpage par "
            "famille sur si peu de familles est quasi déterminé et laisse des "
            "effectifs déséquilibrés : il empêche la fuite, il ne produit pas "
            "deux échantillons comparables. Élargir le corpus des questions "
            "(actions D01 et D03) est la seule issue."
        ) if len(families) < 4 else None,
    }


def check_leakage(queries: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Vérifie qu'aucun document ni passage n'apparaît dans deux partitions.

    Deux fuites distinctes sont cherchées :

    - **par famille de textes** : un réglage fait sur un code se mesurerait sur
      le même code ;
    - **par passage** : un même `chunk_id` servant de référence dans deux
      partitions rend la mesure de test partiellement connue d'avance.
    """
    families: dict[str, set[str]] = defaultdict(set)
    chunks: dict[str, set[str]] = defaultdict(set)

    for item in queries:
        split = item.get("split", Split.UNASSIGNED.value)
        if split in {Split.UNASSIGNED.value}:
            continue
        for source in item.get("relevant_sources") or []:
            families[document_family(source)].add(split)
        for chunk_id in item.get("relevant_chunk_ids") or []:
            chunks[chunk_id].add(split)

    evaluated = {Split.DEVELOPMENT.value, Split.TEST.value}
    family_leaks = sorted(
        family for family, splits in families.items()
        if len(splits & evaluated) > 1
    )
    chunk_leaks = sorted(
        chunk_id for chunk_id, splits in chunks.items()
        if len(splits & evaluated) > 1
    )

    return {
        "familles_partagees": family_leaks,
        "passages_partages": chunk_leaks[:50],
        "passages_partages_total": len(chunk_leaks),
        "propre": not family_leaks and not chunk_leaks,
        "note": (
            "« Propre » signifie qu'aucune famille ni aucun passage n'est commun "
            "au développement et au test. La régression est exclue de ce "
            "contrôle : elle recoupe volontairement les deux."
        ),
    }


# ── D02 · conditions bilingues ────────────────────────────────────────────────

def bilingual_conditions(queries: list[dict[str, Any]]) -> dict[str, Any]:
    """
    État des quatre conditions bilingues exigées par D02.

    Les conditions sont FR→FR, EN→EN, FR→EN et EN→FR : la langue de la question
    croisée avec celle du document attendu. Une paire est **exploitable** quand
    ses deux versions portent le même `bilingual_pair_id` et visent les mêmes
    articles — sans quoi l'écart mesuré entre langues inclut l'écart entre
    documents, et l'ISB ne signifie rien.
    """
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unpaired: list[str] = []
    for item in queries:
        pair_id = item.get("bilingual_pair_id")
        if pair_id:
            pairs[pair_id].append(item)
        else:
            unpaired.append(item.get("id", "?"))

    complete: list[str] = []
    inconsistent: list[dict[str, Any]] = []
    for pair_id, members in pairs.items():
        languages = {str(m.get("language", "")).lower()[:2] for m in members}
        if not {"fr", "en"} <= languages:
            inconsistent.append({
                "pair_id": pair_id,
                "probleme": f"langues présentes : {sorted(languages)}",
            })
            continue
        article_sets = [frozenset(m.get("relevant_articles") or []) for m in members]
        if len(set(article_sets)) > 1:
            inconsistent.append({
                "pair_id": pair_id,
                "probleme": (
                    "les deux versions ne visent pas les mêmes articles : "
                    "l'écart mesuré mêlerait langue et document"
                ),
                "articles": [sorted(s) for s in article_sets],
            })
            continue
        complete.append(pair_id)

    # Conditions croisées : réalisables seulement si des versions parallèles
    # vérifiées existent pour les documents visés.
    languages = Counter(str(item.get("language", "")).lower()[:2] for item in queries)
    return {
        "paires_completes": sorted(complete),
        "paires_incoherentes": inconsistent,
        "questions_non_appariees": unpaired,
        "questions_par_langue": dict(languages),
        "conditions": {
            "fr_vers_fr": languages.get("fr", 0),
            "en_vers_en": languages.get("en", 0),
            # Les conditions croisées exigent des versions parallèles vérifiées
            # du même texte. Le plan est explicite : « à défaut, limiter
            # explicitement la conclusion ».
            "fr_vers_en": len(complete),
            "en_vers_fr": len(complete),
        },
        "note": (
            "Sans paires complètes, l'ISB compare des questions portant sur des "
            "documents différents : l'effet de la langue y est confondu avec "
            "celui du texte. Les conditions croisées FR→EN et EN→FR exigent des "
            "versions parallèles vérifiées ; à défaut, la conclusion doit être "
            "limitée explicitement (action D02)."
        ),
    }


# ── D03 · couverture des scénarios ────────────────────────────────────────────

def scenario_coverage(queries: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Matrice de couverture : quels scénarios, domaines et profils sont éprouvés.

    Rend explicites les cases vides. Le plan avertit : « ne pas présenter deux
    codes comme représentatifs de toute l'administration » — cette matrice est
    ce qui permet de tenir l'avertissement.
    """
    scenarios = Counter(item.get("scenario_type", "inconnu") for item in queries)
    domains = Counter(item.get("domain") or "non_renseigne" for item in queries)
    profiles = Counter(item.get("profile") or "non_renseigne" for item in queries)
    families = Counter(
        document_family(source)
        for item in queries
        for source in (item.get("relevant_sources") or ["inconnue"])
    )
    difficulties = Counter(item.get("difficulty") or "non_renseignee" for item in queries)

    missing_scenarios = [
        scenario.value for scenario in ScenarioType if scenarios.get(scenario.value, 0) == 0
    ]
    abstention_cases = sum(1 for item in queries if item.get("expect_abstention"))

    return {
        "questions": len(queries),
        "par_scenario": dict(scenarios),
        "scenarios_absents": missing_scenarios,
        "par_domaine": dict(domains),
        "par_profil": dict(profiles),
        "par_famille_de_textes": dict(families),
        "par_difficulte": dict(difficulties),
        "cas_d_abstention_attendue": abstention_cases,
        "constats": _coverage_findings(
            len(queries), scenarios, profiles, families, abstention_cases
        ),
    }


def _coverage_findings(
    total: int,
    scenarios: Counter,
    profiles: Counter,
    families: Counter,
    abstention_cases: int,
) -> list[str]:
    findings: list[str] = []
    if len(families) <= 2:
        findings.append(
            f"{len(families)} famille(s) de textes seulement : le jeu ne peut pas "
            "étayer une conclusion sur l'administration camerounaise dans son "
            "ensemble, quel que soit le score obtenu."
        )
    if len(profiles) <= 1:
        findings.append(
            f"un seul profil d'usager ({', '.join(profiles)}) : rien ne mesure "
            "l'adaptation de la réponse au profil, que le mémoire revendique."
        )
    if abstention_cases == 0:
        findings.append(
            "aucune question dont la réponse attendue est l'abstention : la "
            "courbe risque-couverture n'a pas de point d'appui, et le "
            "comportement de refus n'est pas éprouvé."
        )
    if len(scenarios) <= 1:
        findings.append(
            "un seul type de scénario : toutes les questions demandent ce que dit "
            "un article. Les demandes administratives, ambiguïtés, questions de "
            "temporalité et synthèses ne sont pas éprouvées (action D03)."
        )
    if total < 60:
        findings.append(
            f"{total} questions : en deçà des 60 intentions proposées par le plan "
            "pour la présélection, et très en deçà de ce qu'exigerait une "
            "estimation de précision avec intervalle serré."
        )
    return findings


# ── Validation ────────────────────────────────────────────────────────────────

def validate(queries: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Contrôle structurel du jeu. Renvoie les problèmes, ne lève pas.

    Les erreurs empêchent une mesure correcte ; les avertissements signalent une
    portée limitée. La distinction compte : une mesure peut être juste et de
    portée faible, et la confondre avec une mesure fausse conduirait à tout
    rejeter ou à tout accepter.
    """
    errors: list[str] = []
    warnings: list[str] = []

    identifiers = Counter(item.get("id") for item in queries)
    for identifier, count in identifiers.items():
        if count > 1:
            errors.append(f"identifiant en double : {identifier} ({count} fois)")
        if not identifier:
            errors.append("question sans identifiant")

    valid_scenarios = {s.value for s in ScenarioType}
    valid_splits = {s.value for s in Split}
    valid_statuses = {s.value for s in AnnotationStatus}

    for item in queries:
        identifier = item.get("id", "?")
        if not (item.get("query") or "").strip():
            errors.append(f"{identifier} : question vide")
        if str(item.get("language", "")).lower()[:2] not in {"fr", "en"}:
            errors.append(f"{identifier} : langue absente ou non reconnue")

        scenario = item.get("scenario_type")
        if scenario and scenario not in valid_scenarios:
            errors.append(f"{identifier} : type de scénario inconnu « {scenario} »")
        split = item.get("split")
        if split and split not in valid_splits:
            errors.append(f"{identifier} : partition inconnue « {split} »")
        status = item.get("status")
        if status and status not in valid_statuses:
            errors.append(f"{identifier} : statut inconnu « {status} »")

        expects_abstention = bool(item.get("expect_abstention"))
        chunks = item.get("relevant_chunk_ids") or []
        if not chunks and not expects_abstention:
            errors.append(
                f"{identifier} : aucun passage de référence et abstention non attendue — "
                "toute métriqué de pertinence y vaudra zéro sans que le système soit en cause"
            )
        if chunks and expects_abstention:
            errors.append(
                f"{identifier} : abstention attendue mais des passages de référence "
                "sont désignés — les deux ne peuvent pas être vrais"
            )

        if not item.get("relevant_sources") and not expects_abstention:
            warnings.append(f"{identifier} : aucune source nommée, découpage sans fuite impossible")

        annotations = item.get("annotations") or []
        if status == AnnotationStatus.DOUBLE_ANNOTATED.value and len(annotations) < 2:
            errors.append(
                f"{identifier} : statut « annotee_deux_fois » mais "
                f"{len(annotations)} annotation(s) enregistrée(s)"
            )
        if status == AnnotationStatus.ADJUDICATED.value and not item.get("answer_elements"):
            errors.append(
                f"{identifier} : statut « adjugee » mais aucun élément de réponse de référence"
            )

    references = [item for item in queries if _is_reference(item)]
    if not references:
        warnings.append(
            f"aucune des {len(queries)} questions n'est utilisable comme référence : "
            "toutes sont provisoires, faute de double annotation et d'adjudication "
            "(action D01). Les mesures obtenues restent indicatives."
        )

    return {
        "questions": len(queries),
        "references_utilisables": len(references),
        "erreurs": errors,
        "avertissements": warnings,
        "valide": not errors,
    }


def _is_reference(item: dict[str, Any]) -> bool:
    return item.get("status") in {
        AnnotationStatus.ADJUDICATED.value,
        AnnotationStatus.DOUBLE_ANNOTATED.value,
    }


def inter_annotator_agreement(queries: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Accord inter-annotateurs sur le caractère répondable d'une question.

    C'est le jugement le plus simple à apparier, et le plus décisif : si deux
    juristes ne s'accordent pas sur le fait que le corpus permet de répondre,
    aucune mesure d'exactitude sur cette question n'a de sens. L'accord sur les
    éléments de réponse demandera un appariement plus fin, hors de portée sans
    annotations réelles.
    """
    from app.services.evaluation.measures import cohen_kappa

    pairs: list[tuple[Any, Any]] = []
    for item in queries:
        annotations = item.get("annotations") or []
        if len(annotations) < 2:
            continue
        first, second = annotations[0], annotations[1]
        pairs.append((bool(first.get("unanswerable")), bool(second.get("unanswerable"))))

    result = cohen_kappa(pairs)
    result["questions_doublement_annotees"] = len(pairs)
    result["jugement"] = "question répondable depuis le corpus (oui / non)"
    result["note"] = (
        "κ calculé avant adjudication, comme l'exige D01. Un κ indéfini "
        "signifie que les annotateurs ont employé une seule étiquette, non "
        "qu'ils s'accordent parfaitement."
    )
    return result


def diagnose(metadata: dict[str, Any], queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Rapport complet : validation, couverture, bilinguisme, fuites, accord."""
    return {
        "metadata": {
            "dataset_name": metadata.get("dataset_name"),
            "version": metadata.get("version"),
            "schema_version": metadata.get("schema_version"),
        },
        "validation": validate(queries),
        "couverture": scenario_coverage(queries),
        "bilinguisme": bilingual_conditions(queries),
        "fuites": check_leakage(queries),
        "accord_inter_annotateurs": inter_annotator_agreement(queries),
    }
