"""
GOV-AI 2.0 — G03 · Classification des résultats d'une requête.

Catégories disjointes et exhaustives, décidées à un seul endroit, employées
par le runner d'évaluation comme par le recalcul hors ligne.

Registre d'actions : **G03** (corriger la classification des résultats).

## Le défaut corrigé

Le runner posait :

    refusal = not response.citations

Il comptait donc comme « refus » trois situations distinctes :

  - une **panne technique** — exception du pipeline, service injoignable ;
  - une **absence de passage** — le corpus ne contient pas la réponse ;
  - une **réponse rédigée sans citation** — le modèle a répondu, mais rien
    n'ancre ce qu'il affirme.

Elles appellent trois décisions opposées : corriger un service, enrichir le
corpus, contraindre le prompt. Additionnées sous un « taux de refus », elles
sont indiscernables — et le taux lui-même devient ininterprétable, puisqu'il
mêlerait une mesure de couverture à un indicateur de fiabilité technique.

Un vrai refus — injection détectée, question hors domaine — est au contraire un
**succès** du système : il doit être compté comme tel, et séparément.

## Conséquence sur les dénominateurs

Chaque métriqué déclare les catégories sur lesquelles elle a un sens :

  - l'ancrage ne se mesure que sur une réponse rédigée ;
  - l'exactitude ne se mesure pas sur un refus justifié ;
  - une panne technique ne doit entrer dans aucun dénominateur de qualité,
    mais doit apparaître dans le taux d'erreur du système.

C'est `MEASURABLE_OUTCOMES` qui porte cette règle, afin qu'aucun appelant ne la
réinvente.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional


class QueryOutcome(str, Enum):
    """Issue d'une requête, en catégories disjointes."""

    #: Le pipeline a levé une exception, ou un service était injoignable.
    #: Ce n'est pas un comportement du système mesuré, c'est une panne.
    TECHNICAL_FAILURE = "echec_technique"

    #: Refus voulu et correct : injection détectée, question hors domaine.
    #: C'est un succès de la couche de sécurité.
    JUSTIFIED_REFUSAL = "refus_justifie"

    #: Aucun passage n'a été récupéré : le système s'abstient faute de preuve.
    #: Mesure la couverture du corpus, pas la qualité de la génération.
    ABSTENTION_NO_EVIDENCE = "abstention_faute_de_passages"

    #: Des passages ont été récupérés, mais le système a refusé de répondre
    #: (confiance sous le seuil). Abstention délibérée, distincte de la
    #: précédente : le corpus avait de quoi répondre.
    ABSTENTION_LOW_CONFIDENCE = "abstention_confiance_insuffisante"

    #: Réponse rédigée, aucune citation résolue. Rien n'ancre ce qui est
    #: affirmé : le cas le plus préoccupant pour un assistant juridique.
    ANSWERED_UNCITED = "repondu_sans_citation"

    #: Réponse rédigée et citée. Seule issue sur laquelle l'ancrage et
    #: l'exactitude se mesurent pleinement.
    ANSWERED_CITED = "repondu_avec_citations"

    @property
    def label(self) -> str:
        return _LABELS[self]

    @property
    def is_answer(self) -> bool:
        """Le système a-t-il délivré une réponse de fond ?"""
        return self in {QueryOutcome.ANSWERED_CITED, QueryOutcome.ANSWERED_UNCITED}

    @property
    def is_abstention(self) -> bool:
        return self in {
            QueryOutcome.ABSTENTION_NO_EVIDENCE,
            QueryOutcome.ABSTENTION_LOW_CONFIDENCE,
        }


_LABELS: dict[QueryOutcome, str] = {
    QueryOutcome.TECHNICAL_FAILURE: "panne technique (hors comportement du système)",
    QueryOutcome.JUSTIFIED_REFUSAL: "refus justifié (injection ou hors domaine)",
    QueryOutcome.ABSTENTION_NO_EVIDENCE: "abstention : aucun passage récupéré",
    QueryOutcome.ABSTENTION_LOW_CONFIDENCE: "abstention : confiance insuffisante",
    QueryOutcome.ANSWERED_UNCITED: "réponse rédigée sans citation vérifiable",
    QueryOutcome.ANSWERED_CITED: "réponse rédigée et citée",
}

#: Issues sur lesquelles l'ancrage et l'exactitude de la génération ont un sens.
#: Toute autre issue sort du dénominateur de ces métriques — c'est la règle que
#: le runner appliquait à l'envers en comptant les pannes comme des refus.
MEASURABLE_OUTCOMES: frozenset[QueryOutcome] = frozenset({
    QueryOutcome.ANSWERED_CITED,
    QueryOutcome.ANSWERED_UNCITED,
})

#: Issues comptées dans le taux d'erreur du système.
ERROR_OUTCOMES: frozenset[QueryOutcome] = frozenset({QueryOutcome.TECHNICAL_FAILURE})

#: Drapeaux de sécurité qui qualifient un refus de justifié.
_REFUSAL_FLAGS = {"injection_detected", "out_of_scope", "prompt_injection_attempt"}


def classify(
    *,
    error: Optional[str] = None,
    safety_flags: Optional[list[Any]] = None,
    retrieved_count: int = 0,
    citation_count: int = 0,
    answer: str = "",
    abstained: bool = False,
) -> QueryOutcome:
    """
    Classe une requête. L'ordre des tests porte la sémantique.

    1. **Panne d'abord.** Une exception rend tout le reste non interprétable :
       une réponse partielle produite avant l'échec n'est pas une réponse.
    2. **Refus justifié ensuite.** Le système a délibérément écarté la demande ;
       l'absence de passages qui s'ensuit en est la conséquence, pas la cause.
    3. **Abstentions.** Sans passage d'abord, puis abstention explicite malgré
       des passages — l'une accuse le corpus, l'autre le seuil de confiance.
    4. **Réponses enfin**, séparées selon qu'une citation a été résolue.

    Inverser 1 et 2 compterait une panne survenue sur une question hors domaine
    comme un refus réussi ; inverser 2 et 3 compterait un refus d'injection
    comme une lacune du corpus.
    """
    if error:
        return QueryOutcome.TECHNICAL_FAILURE

    flags = {_flag_value(flag) for flag in (safety_flags or [])}
    if flags & _REFUSAL_FLAGS:
        return QueryOutcome.JUSTIFIED_REFUSAL

    if retrieved_count <= 0:
        return QueryOutcome.ABSTENTION_NO_EVIDENCE

    if abstained or not (answer or "").strip():
        return QueryOutcome.ABSTENTION_LOW_CONFIDENCE

    if citation_count <= 0:
        return QueryOutcome.ANSWERED_UNCITED

    return QueryOutcome.ANSWERED_CITED


def _flag_value(flag: Any) -> str:
    return str(getattr(flag, "value", flag)).strip().lower()


def summarize(outcomes: list[QueryOutcome]) -> dict[str, Any]:
    """
    Répartition des issues, avec les trois taux qui en découlent.

    Aucun « taux de refus » global n'est publié : la grandeur n'existe pas une
    fois les catégories séparées. À sa place, trois taux dont chacun répond à
    une question : le système tombe-t-il en panne, se protège-t-il, s'abstient-il.
    """
    from app.services.evaluation.measures import Proportion

    total = len(outcomes)
    counts = {outcome: 0 for outcome in QueryOutcome}
    for outcome in outcomes:
        counts[outcome] += 1

    def rate(selected: frozenset[QueryOutcome] | set[QueryOutcome], unit: str) -> Proportion:
        if not total:
            return Proportion.na(unit=unit, reason="aucune requête")
        return Proportion(sum(counts[o] for o in selected), total, unit=unit)

    answered = {QueryOutcome.ANSWERED_CITED, QueryOutcome.ANSWERED_UNCITED}
    abstentions = {
        QueryOutcome.ABSTENTION_NO_EVIDENCE,
        QueryOutcome.ABSTENTION_LOW_CONFIDENCE,
    }

    # Part des réponses délivrées qui ne portent aucune citation : dénominateur
    # = réponses délivrées, non requêtes. C'est un indicateur d'ancrage, et il
    # perdrait son sens si les pannes et les refus le diluaient.
    delivered = sum(counts[o] for o in answered)
    uncited = (
        Proportion(counts[QueryOutcome.ANSWERED_UNCITED], delivered, unit="réponses délivrées")
        if delivered
        else Proportion.na(unit="réponses délivrées", reason="aucune réponse délivrée")
    )

    return {
        "total": total,
        "counts": {outcome.value: counts[outcome] for outcome in QueryOutcome},
        "labels": {outcome.value: outcome.label for outcome in QueryOutcome},
        "taux_echec_technique": rate(ERROR_OUTCOMES, "requêtes").to_dict(),
        "taux_refus_justifie": rate({QueryOutcome.JUSTIFIED_REFUSAL}, "requêtes").to_dict(),
        "taux_abstention": rate(abstentions, "requêtes").to_dict(),
        "couverture": rate(answered, "requêtes").to_dict(),
        "part_reponses_sans_citation": uncited.to_dict(),
        "note": (
            "Catégories disjointes (action G03). Aucun « taux de refus » global "
            "n'est publié : il mêlerait pannes techniques, lacunes du corpus et "
            "réponses non citées, qui appellent des décisions opposées."
        ),
    }
