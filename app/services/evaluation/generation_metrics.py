"""
GOV-AI 2.0 — Métriques de génération (§5.4 du mémoire).

Registre d'actions : **G01** (séparer proxies et groundedness), **P03**
(harmoniser formules et dénominateurs), **G03** (classification des résultats).

## Ce que ce module mesure, sous son vrai nom

Trois grandeurs étaient publiées sous des noms qui promettaient davantage que
ce qu'elles mesurent. Les noms sont corrigés, les calculs conservés : ils
restent utiles comme indicateurs bon marché, à condition de ne pas être lus
comme des mesures de qualité juridique.

| Publié avant | Mesure réellement | Nom retenu |
| --- | --- | --- |
| `faithfulness` | recouvrement de bigrammes entre les phrases de la réponse et le contexte | `context_bigram_overlap` |
| `hallucination_rate` | le complément du précédent | **supprimé** |
| `citation_precision` | correspondance entre un nom de fichier cité et un nom de source récupérée | `citation_source_match` |

Pourquoi `hallucination_rate` disparaît plutôt que d'être renommé : il
n'apportait aucune information que `context_bigram_overlap` ne porte déjà, et
son nom affirmait qu'une phrase sans bigramme commun avec le contexte est une
hallucination. Une paraphrase correcte en est une par cette définition ; une
négation inversée partageant tout son vocabulaire avec le contexte n'en est pas
une. Le signe est donc faux dans les deux sens.

`groundedness` (G) existe désormais comme grandeur distincte, définie par le
plan comme « assertions soutenues / assertions factuelles vérifiables ». Elle
**exige une annotation propositionnelle** : décomposer la réponse en assertions
et juger chacune au regard du contexte. Aucune heuristique ne la produit, et ce
module ne prétend pas la calculer — il l'accepte en entrée et l'agrège
correctement (macro et micro, NA sur dénominateur vide).

## Le soutien du contexte n'est pas l'exactitude juridique

Rappel du plan, qui vaut avertissement permanent : « Soutien du contexte ≠
exactitude juridique actuelle ». Une réponse parfaitement ancrée dans un
article abrogé est pleinement soutenue et juridiquement fausse. `exactitude`
est donc une grandeur séparée, elle aussi annotée.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional

from app.services.evaluation.measures import (
    AggregatedProportion,
    Proportion,
    aggregate,
    symmetry_index,
)
from app.services.evaluation.outcome import (
    MEASURABLE_OUTCOMES,
    QueryOutcome,
)
from app.services.evaluation.outcome import summarize as summarize_outcomes

#: Seuil de recouvrement au-delà duquel une phrase est tenue pour « recouvrante ».
#: Valeur héritée de l'implémentation précédente, conservée pour que les
#: comparaisons avec les mesures du 17 septembre restent possibles.
DEFAULT_OVERLAP_RATIO = 0.3

_CITATION_PATTERN = re.compile(r"\[(?:Source|Src|Ref)\s*:\s*[^\]]+\]", re.IGNORECASE)

#: Phrases trop courtes pour porter une assertion vérifiable (titres, « En
#: résumé : »). Seuil hérité, conservé pour la comparabilité.
_MIN_SENTENCE_CHARS = 20


@dataclass
class GenerationMetrics:
    """
    Métriques de génération agrégées.

    Chaque champ est une `Proportion` ou un agrégat macro/micro : aucune valeur
    nue, afin que le numérateur et le dénominateur accompagnent toujours le
    résultat publié.
    """

    # ── Proxies lexicaux (bon marché, non probants) ───────────────────────────
    context_bigram_overlap: AggregatedProportion | None = None
    citation_source_match: AggregatedProportion | None = None
    keyword_recall: AggregatedProportion | None = None

    # ── Grandeurs annotées (probantes, absentes sans annotation) ───────────────
    groundedness: AggregatedProportion | None = None
    accuracy: AggregatedProportion | None = None
    completeness: AggregatedProportion | None = None
    citation_coverage: AggregatedProportion | None = None

    # ── Symétrie bilingue ─────────────────────────────────────────────────────
    isb_overlap: Proportion = field(default_factory=lambda: Proportion.na())
    isb_groundedness: Proportion = field(default_factory=lambda: Proportion.na())

    # ── Volumétrie ────────────────────────────────────────────────────────────
    avg_citations_per_answer: Optional[float] = None
    avg_answer_chars: Optional[float] = None
    num_responses: int = 0
    num_measurable: int = 0
    outcomes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "proxies_lexicaux": {
                "context_bigram_overlap": _opt(self.context_bigram_overlap),
                "citation_source_match": _opt(self.citation_source_match),
                "keyword_recall": _opt(self.keyword_recall),
                "avertissement": (
                    "Indicateurs lexicaux calculés sans juge ni annotation. Ils "
                    "ne mesurent ni l'ancrage propositionnel ni l'exactitude "
                    "juridique, et ne doivent pas être publiés comme tels "
                    "(action G01)."
                ),
            },
            "grandeurs_annotees": {
                "groundedness": _opt(self.groundedness),
                "exactitude": _opt(self.accuracy),
                "completude": _opt(self.completeness),
                "couverture_citations": _opt(self.citation_coverage),
                "note": (
                    "NA en l'absence d'annotation propositionnelle. Le soutien "
                    "du contexte n'est pas l'exactitude juridique : une réponse "
                    "ancrée dans un article abrogé est soutenue et fausse."
                ),
            },
            "symetrie_bilingue": {
                "isb_sur_recouvrement": self.isb_overlap.to_dict(),
                "isb_sur_groundedness": self.isb_groundedness.to_dict(),
                "note": (
                    "L'ISB mesure l'équité entre langues, jamais la qualité : "
                    "deux conditions également mauvaises donnent 1. À publier "
                    "avec la qualité absolue par condition."
                ),
            },
            "volumetrie": {
                "citations_par_reponse": self.avg_citations_per_answer,
                "caracteres_par_reponse": self.avg_answer_chars,
                "reponses": self.num_responses,
                "reponses_mesurables": self.num_measurable,
            },
            "issues": self.outcomes,
            "meets_constraints": self.meets_constraints(),
        }

    def meets_constraints(self) -> dict[str, Optional[bool]]:
        """
        Contraintes C4–C6 du mémoire, avec None quand elles ne sont pas évaluables.

        Les contraintes portent sur la précision des citations, le taux
        d'hallucination et l'ISB. Deux d'entre elles ne peuvent pas être
        tranchées en l'état :

        - la précision des citations exige de vérifier le lien citation→assertion,
          ce que `citation_source_match` ne fait pas (il compare des noms de
          fichiers) ;
        - le taux d'hallucination exige une annotation propositionnelle.

        Renvoyer `False` laisserait croire à un échec mesuré, `True` à un
        succès. `None` dit qu'il n'y a pas de mesure — ce qui est l'état réel
        avant le lot L5.
        """
        isb = self.isb_groundedness.value
        groundedness = self.groundedness.macro.value if self.groundedness else None
        coverage = self.citation_coverage.macro.value if self.citation_coverage else None

        return {
            "citation_precision_ge_95pct": (
                None if coverage is None else coverage >= 0.95
            ),
            "groundedness_ge_95pct": (
                None if groundedness is None else groundedness >= 0.95
            ),
            "isb_ge_85pct": None if isb is None else isb >= 0.85,
        }


def _opt(value: AggregatedProportion | None) -> Optional[dict[str, Any]]:
    return value.to_dict() if value is not None else None


# ── Proxies lexicaux ──────────────────────────────────────────────────────────

def count_citations_in_response(answer: str) -> int:
    """Nombre de marqueurs [Source: …] présents dans la réponse."""
    return len(_CITATION_PATTERN.findall(answer))


def citation_source_match(answer: str, retrieved_source_names: list[str]) -> Proportion:
    """
    Part des citations dont le nom de source figure parmi les sources récupérées.

    **Ce n'est pas la précision des citations.** La convention du plan définit
    celle-ci comme « liens citation-assertion valides / liens examinés », avec
    vérification de la source, de l'article ou de la page, et du soutien
    effectif de l'assertion. Ici, seul le nom de fichier est rapproché : une
    citation désignant le bon document et le mauvais article est comptée juste.

    Renvoie NA quand la réponse ne contient aucune citation. L'implémentation
    précédente renvoyait 0.0, ce qui confondait « aucune citation produite »
    avec « toutes les citations fausses » — deux défauts aux remèdes opposés.
    Le plan l'exige : « absence de citations classée, jamais précision
    parfaite » ; elle est donc classée par `QueryOutcome.ANSWERED_UNCITED`, et
    sortie de ce dénominateur.
    """
    citations = _CITATION_PATTERN.findall(answer)
    if not citations:
        return Proportion.na(
            unit="citations examinées",
            reason="aucune citation dans la réponse (issue repondu_sans_citation)",
        )

    sources_folded = {_fold(name) for name in retrieved_source_names if name}
    matched = 0
    for citation in citations:
        inner = citation.strip("[]")
        parts = inner.split(":", 1)
        if len(parts) < 2:
            continue
        cited = _fold(parts[1].split(",")[0])
        if cited and any(cited in source or source in cited for source in sources_folded):
            matched += 1

    return Proportion(matched, len(citations), unit="citations examinées")


def context_bigram_overlap(
    answer: str,
    context_chunks: list[str],
    min_overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> Proportion:
    """
    Part des phrases de la réponse partageant assez de bigrammes avec le contexte.

    Indicateur lexical, sans juge ni annotation. Il détecte une réponse écrite
    en dehors du contexte fourni ; il ne détecte pas une erreur de droit, et il
    pénalise une paraphrase correcte.

    Renvoie NA pour une réponse vide ou sans phrase assez longue, et pour un
    contexte vide. L'implémentation précédente renvoyait **1.0** sur réponse
    vide — « une réponse vide n'hallucine rien » — ce qui donnait une fidélité
    parfaite à un système qui ne répond jamais. Le plan tranche :
    « Dénominateur vide : NA, pas 1 ».
    """
    sentences = [
        s.strip() for s in re.split(r"[.!?]\s+", answer or "")
        if len(s.strip()) > _MIN_SENTENCE_CHARS
    ]
    if not sentences:
        return Proportion.na(
            unit="phrases de la réponse",
            reason="réponse vide ou sans phrase assez longue pour porter une assertion",
        )

    context_text = " ".join(context_chunks or []).lower()
    if not context_text.strip():
        return Proportion.na(
            unit="phrases de la réponse",
            reason="aucun contexte fourni : le recouvrement n'a pas de référence",
        )

    context_bigrams = _get_ngrams(context_text, n=2)
    overlapping = 0
    considered = 0
    for sentence in sentences:
        sentence_bigrams = _get_ngrams(sentence.lower(), n=2)
        if not sentence_bigrams:
            continue
        considered += 1
        if len(sentence_bigrams & context_bigrams) / len(sentence_bigrams) >= min_overlap_ratio:
            overlapping += 1

    if considered == 0:
        return Proportion.na(
            unit="phrases de la réponse",
            reason="aucune phrase ne produit de bigramme",
        )
    return Proportion(overlapping, considered, unit="phrases de la réponse")


def keyword_recall(answer: str, gold_keywords: list[str]) -> Proportion:
    """
    Part des mots-clés attendus retrouvés dans la réponse.

    Tirés du texte de l'article de référence : une réponse juste les reprend
    presque toujours. Comparaison insensible à la casse et aux accents, le
    modèle écrivant parfois « prorogee » pour « prorogée ».

    NA quand la question ne porte pas de mots-clés annotés : la précédente
    version renvoyait 0.0, ce qui faisait baisser la moyenne pour les questions
    non annotées au lieu de les écarter.
    """
    if not gold_keywords:
        return Proportion.na(
            unit="mots-clés attendus",
            reason="aucun mot-clé annoté pour cette question",
        )
    folded = _fold(answer)
    found = sum(1 for keyword in gold_keywords if _fold(keyword) in folded)
    return Proportion(found, len(gold_keywords), unit="mots-clés attendus")


def _fold(text: str) -> str:
    """Minuscule, sans accents, espaces réduits : « Prorogée » = « prorogee »."""
    decomposed = unicodedata.normalize("NFD", (text or "").lower())
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", stripped).replace("’", "'").strip()


def _get_ngrams(text: str, n: int = 2) -> set[tuple[str, ...]]:
    tokens = text.split()
    return set(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


# ── Grandeurs annotées ────────────────────────────────────────────────────────

def groundedness_from_annotation(
    supported_claims: Optional[int],
    verifiable_claims: Optional[int],
) -> Proportion:
    """
    G = assertions soutenues / assertions factuelles vérifiables.

    Attend le résultat d'une annotation propositionnelle. NA quand la réponse ne
    contient aucune assertion factuelle vérifiable — cas d'un refus ou d'une
    réponse purement procédurale. Le plan l'exige : « Dénominateur vide : NA,
    pas 1 ».
    """
    if verifiable_claims is None or supported_claims is None:
        return Proportion.na(
            unit="assertions vérifiables",
            reason="annotation propositionnelle absente",
        )
    if verifiable_claims <= 0:
        return Proportion.na(
            unit="assertions vérifiables",
            reason="aucune assertion factuelle vérifiable dans la réponse",
        )
    return Proportion(supported_claims, verifiable_claims, unit="assertions vérifiables")


def citation_coverage_from_annotation(
    claims_with_valid_citation: Optional[int],
    claims_requiring_evidence: Optional[int],
) -> Proportion:
    """
    Couverture = assertions nécessitant une preuve et dotées d'une citation
    valide / assertions nécessitant une preuve.

    Complément indispensable de la précision : un système qui ne produit qu'une
    seule citation, juste, atteint une précision de 1 avec une couverture
    presque nulle. Publier la précision seule rendrait ce système excellent.
    """
    if claims_requiring_evidence is None or claims_with_valid_citation is None:
        return Proportion.na(
            unit="assertions nécessitant une preuve",
            reason="annotation des liens citation-assertion absente",
        )
    if claims_requiring_evidence <= 0:
        return Proportion.na(
            unit="assertions nécessitant une preuve",
            reason="aucune assertion ne nécessite de preuve dans cette réponse",
        )
    return Proportion(
        claims_with_valid_citation,
        claims_requiring_evidence,
        unit="assertions nécessitant une preuve",
    )


def _annotated(record: dict, numerator_key: str, denominator_key: str, builder) -> Proportion:
    return builder(record.get(numerator_key), record.get(denominator_key))


# ── Agrégation ────────────────────────────────────────────────────────────────

def aggregate_generation_metrics(responses: list[dict]) -> GenerationMetrics:
    """
    Agrège les métriques de génération.

    Chaque réponse porte :
      answer, context_chunks, retrieved_source_names, language, gold_keywords,
      outcome (`QueryOutcome` ou sa valeur), et, si annotée :
      supported_claims / verifiable_claims,
      cited_claims / claims_requiring_evidence,
      correct_claims / judged_claims,
      covered_elements / expected_elements.

    Les proxies ne sont calculés que sur les issues de `MEASURABLE_OUTCOMES` :
    une panne technique et un refus justifié n'entrent dans aucun dénominateur
    de qualité (action G03). Ils figurent en revanche dans la répartition des
    issues, où ils sont comptés pour ce qu'ils sont.
    """
    total = len(responses)
    if total == 0:
        return GenerationMetrics(outcomes=summarize_outcomes([]))

    outcomes: list[QueryOutcome] = [_resolve_outcome(record) for record in responses]
    measurable = [
        record for record, outcome in zip(responses, outcomes)
        if outcome in MEASURABLE_OUTCOMES
    ]

    overlaps: list[Proportion] = []
    matches: list[Proportion] = []
    keywords: list[Proportion] = []
    grounded: list[Proportion] = []
    coverage: list[Proportion] = []
    accuracy: list[Proportion] = []
    completeness: list[Proportion] = []

    citation_counts: list[int] = []
    answer_lengths: list[int] = []
    overlap_by_language: dict[str, list[float]] = {"fr": [], "en": []}
    grounded_by_language: dict[str, list[float]] = {"fr": [], "en": []}

    for record in measurable:
        answer = record.get("answer", "") or ""
        chunks = record.get("context_chunks") or []
        sources = record.get("retrieved_source_names") or []
        language = str(record.get("language", "fr")).lower()[:2]

        overlap = context_bigram_overlap(answer, chunks)
        match = citation_source_match(answer, sources)
        keyword = keyword_recall(answer, record.get("gold_keywords") or [])
        ground = _annotated(record, "supported_claims", "verifiable_claims",
                            groundedness_from_annotation)
        cover = _annotated(record, "cited_claims", "claims_requiring_evidence",
                           citation_coverage_from_annotation)

        overlaps.append(overlap)
        matches.append(match)
        keywords.append(keyword)
        grounded.append(ground)
        coverage.append(cover)
        accuracy.append(_proportion_or_na(
            record.get("correct_claims"), record.get("judged_claims"),
            "assertions évaluées", "annotation d'exactitude absente",
        ))
        completeness.append(_proportion_or_na(
            record.get("covered_elements"), record.get("expected_elements"),
            "éléments attendus", "éléments attendus non annotés",
        ))

        citation_counts.append(count_citations_in_response(answer))
        answer_lengths.append(len(answer))

        if language in overlap_by_language and overlap.value is not None:
            overlap_by_language[language].append(overlap.value)
        if language in grounded_by_language and ground.value is not None:
            grounded_by_language[language].append(ground.value)

    return GenerationMetrics(
        context_bigram_overlap=aggregate(overlaps, unit="phrases de la réponse"),
        citation_source_match=aggregate(matches, unit="citations examinées"),
        keyword_recall=aggregate(keywords, unit="mots-clés attendus"),
        groundedness=aggregate(grounded, unit="assertions vérifiables"),
        accuracy=aggregate(accuracy, unit="assertions évaluées"),
        completeness=aggregate(completeness, unit="éléments attendus"),
        citation_coverage=aggregate(coverage, unit="assertions nécessitant une preuve"),
        isb_overlap=symmetry_index(
            _mean_or_none(overlap_by_language["fr"]),
            _mean_or_none(overlap_by_language["en"]),
        ),
        isb_groundedness=symmetry_index(
            _mean_or_none(grounded_by_language["fr"]),
            _mean_or_none(grounded_by_language["en"]),
        ),
        avg_citations_per_answer=_mean_or_none(citation_counts),
        avg_answer_chars=_mean_or_none(answer_lengths),
        num_responses=total,
        num_measurable=len(measurable),
        outcomes=summarize_outcomes(outcomes),
    )


def _resolve_outcome(record: dict) -> QueryOutcome:
    """Issue déjà classée par l'appelant, sinon déduite du contenu de la réponse."""
    from app.services.evaluation.outcome import classify

    raw = record.get("outcome")
    if isinstance(raw, QueryOutcome):
        return raw
    if isinstance(raw, str):
        try:
            return QueryOutcome(raw)
        except ValueError:
            pass
    answer = record.get("answer", "") or ""
    return classify(
        error=record.get("error"),
        safety_flags=record.get("safety_flags"),
        retrieved_count=len(record.get("context_chunks") or []),
        citation_count=record.get("citation_count", count_citations_in_response(answer)),
        answer=answer,
    )


def _proportion_or_na(
    numerator: Optional[int],
    denominator: Optional[int],
    unit: str,
    reason: str,
) -> Proportion:
    if numerator is None or denominator is None:
        return Proportion.na(unit=unit, reason=reason)
    if denominator <= 0:
        return Proportion.na(unit=unit, reason=f"dénominateur vide : {unit}")
    return Proportion(numerator, denominator, unit=unit)


def _mean_or_none(values: list[float] | list[int]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


# ── Compatibilité avec les appelants existants ────────────────────────────────
# Conservées parce que `eval/run_eval.py` et le recalcul hors ligne les
# appellent, et parce que reproduire les chiffres du 17 septembre exige la même
# formule. Elles renvoient un flottant et perdent donc la distinction NA : à
# n'employer que pour la comparaison historique, jamais pour publier.

def faithfulness_score(
    answer: str,
    context_chunks: list[str],
    min_overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> float:
    """Ancien nom de `context_bigram_overlap`. NA rendu comme 0.0."""
    value = context_bigram_overlap(answer, context_chunks, min_overlap_ratio).value
    return value if value is not None else 0.0


def citation_precision_score(answer: str, retrieved_source_names: list[str]) -> float:
    """Ancien nom de `citation_source_match`. NA rendu comme 0.0."""
    value = citation_source_match(answer, retrieved_source_names).value
    return value if value is not None else 0.0


def keyword_recall_score(answer: str, gold_keywords: list[str]) -> float:
    """Ancien nom de `keyword_recall`. NA rendu comme 0.0."""
    value = keyword_recall(answer, gold_keywords).value
    return value if value is not None else 0.0
