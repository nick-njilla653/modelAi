"""
GOV-AI 2.0 — P03 · Conventions de mesure : proportions, dénominateurs, NA.

Un type unique pour toute proportion publiée, portant son numérateur et son
dénominateur, et distinguant « mesuré à zéro » de « non mesurable ».

Registre d'actions : **P03** (harmoniser formules et dénominateurs) et **G01**
(séparer proxies et groundedness).

## Le problème que ce module corrige

Le plan d'action fixe une règle explicite : « Dénominateur vide : NA, pas 1 ».
Le code la violait dans les deux sens, et chaque violation produisait un
chiffre publiable mais faux :

- `faithfulness_score` renvoyait **1.0** pour une réponse vide, au motif qu'une
  réponse vide n'hallucine rien. Arithmétiquement défendable, expérimentalement
  trompeur : un système qui ne répond jamais obtenait une fidélité parfaite.
- `citation_precision_score` renvoyait **0.0** en l'absence de citation,
  confondant « aucune citation produite » et « toutes les citations fausses ».
  La première demande de contraindre le prompt, la seconde de corriger la
  résolution des sources.
- `compute_isb` renvoyait **0.0** dès qu'une des deux langues valait zéro,
  rendant un déséquilibre réel indiscernable d'une mesure impossible.

Une proportion sans dénominateur n'est pas zéro, et n'est pas un. Elle n'existe
pas, et c'est ce que `Proportion.na()` exprime.

## Agrégation macro et micro

Le plan demande les deux pour le groundedness : « macro par réponse et micro
sur toutes les assertions ». Elles répondent à deux questions différentes.

- **Macro** : moyenne des proportions par réponse. Chaque réponse pèse autant.
  Répond à « une réponse typique est-elle bien ancrée ? ».
- **Micro** : somme des numérateurs sur somme des dénominateurs. Chaque
  assertion pèse autant. Répond à « quelle part des assertions produites est
  ancrée ? ».

Une réponse d'une seule assertion fausse abaisse autant la macro qu'une réponse
de vingt assertions fausses ; la micro les pondère par leur volume. Publier
l'une sans l'autre laisse croire à un accord qui n'est pas vérifié.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence


@dataclass(frozen=True)
class Proportion:
    """
    Une proportion et ses termes.

    `denominator == 0` signifie non mesurable : `value` vaut alors None et
    `to_dict` publie `null`, jamais 0 ni 1.
    """
    numerator: float
    denominator: float
    #: Ce que le dénominateur compte, en clair. Publié tel quel : une
    #: proportion dont on ignore l'unité n'est pas interprétable, et c'est
    #: l'ambiguïté que le mémoire doit lever (passage ? article ? assertion ?).
    unit: str = ""
    #: Motif de non-mesurabilité, quand il est connu et informatif.
    na_reason: str = ""

    @classmethod
    def na(cls, unit: str = "", reason: str = "") -> "Proportion":
        return cls(numerator=0.0, denominator=0.0, unit=unit, na_reason=reason)

    @property
    def measurable(self) -> bool:
        return self.denominator > 0

    @property
    def value(self) -> Optional[float]:
        if not self.measurable:
            return None
        return self.numerator / self.denominator

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "value": round(self.value, 4) if self.value is not None else None,
            "numerator": _clean(self.numerator),
            "denominator": _clean(self.denominator),
        }
        if self.unit:
            record["unit"] = self.unit
        if not self.measurable:
            record["na"] = True
            record["na_reason"] = self.na_reason or "dénominateur vide"
        return record

    def __str__(self) -> str:
        if not self.measurable:
            return f"NA ({self.na_reason or 'dénominateur vide'})"
        return f"{self.value:.4f} ({_clean(self.numerator)}/{_clean(self.denominator)} {self.unit})".strip()


def _clean(value: float) -> Any:
    """Rend un entier quand la valeur en est un : « 3/7 », non « 3.0/7.0 »."""
    return int(value) if float(value).is_integer() else round(value, 4)


def macro_average(proportions: Sequence[Proportion], unit: str = "réponse") -> Proportion:
    """
    Moyenne des proportions mesurables, chaque élément pesant autant.

    Les éléments NA sont **exclus du dénominateur**, non comptés zéro : une
    question sans assertion vérifiable ne dit rien de la qualité de l'ancrage,
    et la compter ferait baisser la moyenne pour une raison étrangère à ce que
    l'on mesure. Leur nombre est conservé dans `na_reason` pour que la
    sélection reste visible.
    """
    measurable = [p for p in proportions if p.measurable]
    excluded = len(proportions) - len(measurable)
    if not measurable:
        return Proportion.na(
            unit=unit,
            reason=f"aucune des {len(proportions)} observations n'est mesurable",
        )
    total = sum(p.value or 0.0 for p in measurable)
    result = Proportion(numerator=total, denominator=len(measurable), unit=unit)
    if excluded:
        return Proportion(
            numerator=total,
            denominator=len(measurable),
            unit=f"{unit} (sur {len(proportions)}, {excluded} NA exclues)",
        )
    return result


def micro_average(proportions: Sequence[Proportion], unit: str = "") -> Proportion:
    """
    Somme des numérateurs sur somme des dénominateurs : chaque unité pèse autant.
    """
    measurable = [p for p in proportions if p.measurable]
    if not measurable:
        return Proportion.na(
            unit=unit,
            reason=f"aucune des {len(proportions)} observations n'est mesurable",
        )
    return Proportion(
        numerator=sum(p.numerator for p in measurable),
        denominator=sum(p.denominator for p in measurable),
        unit=unit or (measurable[0].unit if measurable else ""),
    )


@dataclass(frozen=True)
class AggregatedProportion:
    """Macro et micro publiées ensemble, jamais l'une sans l'autre."""
    macro: Proportion
    micro: Proportion
    observations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "macro": self.macro.to_dict(),
            "micro": self.micro.to_dict(),
            "observations": self.observations,
        }


def aggregate(proportions: Sequence[Proportion], unit: str = "") -> AggregatedProportion:
    return AggregatedProportion(
        macro=macro_average(proportions),
        micro=micro_average(proportions, unit=unit),
        observations=len(proportions),
    )


# ── Indice de symétrie bilingue ───────────────────────────────────────────────

def symmetry_index(
    score_fr: Optional[float],
    score_en: Optional[float],
) -> Proportion:
    """
    ISB = min(S_FR, S_EN) / max(S_FR, S_EN), avec NA explicite.

    Trois corrections par rapport à `compute_isb` :

    1. **Non mesurable quand une langue manque.** L'implémentation précédente
       renvoyait 0.0, ce qui se lit comme « asymétrie totale » alors que le
       corpus ne contenait simplement aucun document dans l'une des langues —
       ce qui est le cas de l'anglais seul dans ce corpus.
    2. **Non mesurable quand le maximum est nul.** Si les deux langues valent
       zéro, le rapport est indéterminé, pas parfait.
    3. **Le plan demande de publier l'ISB en plus de la qualité absolue, pas à
       sa place** : deux systèmes également mauvais dans les deux langues
       obtiennent un ISB de 1. L'indice mesure l'équité, jamais la qualité, et
       `na_reason` le rappelle lorsqu'il vaut 1 sur des scores faibles.
    """
    if score_fr is None and score_en is None:
        # Cas distinct des deux suivants : ce n'est pas une condition qui
        # manque, c'est la grandeur sous-jacente qui n'est pas mesurée du tout
        # (groundedness sans annotation, par exemple). Dire « condition FR
        # absente » ferait chercher un défaut du corpus là où il n'y en a pas.
        return Proportion.na(
            unit="rapport min/max",
            reason="la grandeur comparée n'est mesurée dans aucune des deux langues",
        )
    if score_fr is None or score_en is None:
        missing = "FR" if score_fr is None else "EN"
        return Proportion.na(
            unit="rapport min/max",
            reason=f"aucune mesure disponible pour la condition {missing}",
        )
    highest = max(score_fr, score_en)
    if highest <= 0:
        return Proportion.na(
            unit="rapport min/max",
            reason="les deux conditions valent zéro : le rapport est indéterminé",
        )
    return Proportion(
        numerator=min(score_fr, score_en),
        denominator=highest,
        unit="rapport min/max",
    )


# ── Courbe risque-couverture (abstention) ─────────────────────────────────────

@dataclass(frozen=True)
class RiskCoveragePoint:
    threshold: float
    coverage: Proportion
    risk: Proportion


def risk_coverage_curve(
    observations: Sequence[tuple[float, Optional[bool]]],
    thresholds: Iterable[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[RiskCoveragePoint]:
    """
    Couverture et risque à seuil variable.

    `observations` associe à chaque demande un score de confiance et un verdict
    de justesse (True/False), ou None quand la justesse n'a pas été annotée.

    Conventions du plan :
      couverture = réponses délivrées / demandes
      risque     = réponses incorrectes / réponses délivrées

    Le risque a pour dénominateur les réponses **délivrées**, non les demandes :
    c'est ce qui permet de lire la courbe comme « en répondant moins, le système
    se trompe-t-il moins souvent quand il répond ? ». Les réponses délivrées mais
    non annotées sortent du dénominateur du risque tout en restant dans celui de
    la couverture — les confondre ferait baisser le risque à mesure que
    l'annotation prend du retard.
    """
    total = len(observations)
    points: list[RiskCoveragePoint] = []
    for threshold in thresholds:
        delivered = [verdict for score, verdict in observations if score >= threshold]
        judged = [verdict for verdict in delivered if verdict is not None]
        incorrect = sum(1 for verdict in judged if verdict is False)

        coverage = (
            Proportion(len(delivered), total, unit="demandes")
            if total
            else Proportion.na(unit="demandes", reason="aucune demande")
        )
        risk = (
            Proportion(incorrect, len(judged), unit="réponses délivrées et annotées")
            if judged
            else Proportion.na(
                unit="réponses délivrées et annotées",
                reason="aucune réponse délivrée annotée à ce seuil",
            )
        )
        points.append(RiskCoveragePoint(threshold=threshold, coverage=coverage, risk=risk))
    return points


# ── Calibration ───────────────────────────────────────────────────────────────

def brier_score(
    predictions: Sequence[tuple[float, bool]],
) -> Proportion:
    """
    Brier = moyenne((p − y)²), applicable seulement si p est une probabilité.

    Le plan avertit : « Ne pas appliquer Brier à un logit brut ». Les
    prédictions hors [0, 1] sont donc refusées plutôt que normalisées en
    silence — le score de confiance actuel est une recopie du score de
    recherche, dont rien n'établit qu'il modélise une probabilité.
    """
    if not predictions:
        return Proportion.na(unit="prédictions", reason="aucune prédiction")
    out_of_range = [p for p, _ in predictions if not 0.0 <= p <= 1.0]
    if out_of_range:
        return Proportion.na(
            unit="prédictions",
            reason=(
                f"{len(out_of_range)} prédictions hors [0, 1] : le score n'est pas "
                "une probabilité, le Brier ne s'y applique pas"
            ),
        )
    total = sum((p - (1.0 if y else 0.0)) ** 2 for p, y in predictions)
    return Proportion(total, len(predictions), unit="prédictions")


def expected_calibration_error(
    predictions: Sequence[tuple[float, bool]],
    bins: int = 10,
) -> dict[str, Any]:
    """
    ECE = Σ (n_bin/N) × |fréquence correcte − confiance moyenne|.

    Le plan rappelle que « ECE dépend des bins et du nombre de cas » et demande
    de publier un diagramme de fiabilité. Le nombre de bins et l'effectif de
    chaque bin sont donc rendus avec la valeur : un ECE sans eux n'est pas
    reproductible, et sur 26 questions la plupart des bins sont vides.
    """
    if not predictions:
        return {"value": None, "na": True, "na_reason": "aucune prédiction", "bins": bins}
    out_of_range = [p for p, _ in predictions if not 0.0 <= p <= 1.0]
    if out_of_range:
        return {
            "value": None,
            "na": True,
            "na_reason": f"{len(out_of_range)} prédictions hors [0, 1]",
            "bins": bins,
        }

    total = len(predictions)
    edges = [i / bins for i in range(bins + 1)]
    diagram: list[dict[str, Any]] = []
    error = 0.0

    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        if index == bins - 1:
            members = [(p, y) for p, y in predictions if low <= p <= high]
        else:
            members = [(p, y) for p, y in predictions if low <= p < high]
        if not members:
            diagram.append({"bin": [round(low, 2), round(high, 2)], "count": 0})
            continue
        mean_confidence = statistics.fmean(p for p, _ in members)
        accuracy = sum(1 for _, y in members if y) / len(members)
        error += (len(members) / total) * abs(accuracy - mean_confidence)
        diagram.append({
            "bin": [round(low, 2), round(high, 2)],
            "count": len(members),
            "mean_confidence": round(mean_confidence, 4),
            "observed_accuracy": round(accuracy, 4),
        })

    return {
        "value": round(error, 4),
        "bins": bins,
        "observations": total,
        "reliability_diagram": diagram,
        "note": (
            "L'ECE dépend du découpage et de l'effectif ; sur un petit jeu la "
            "plupart des bins sont vides. À lire avec le diagramme, jamais seul."
        ),
    }


# ── Accord inter-annotateurs ──────────────────────────────────────────────────

def cohen_kappa(
    annotations: Sequence[tuple[Any, Any]],
) -> dict[str, Any]:
    """
    κ = (p_o − p_e) / (1 − p_e), avant adjudication (action D01).

    Le plan note que « κ peut être indéfini » : c'est le cas quand les deux
    annotateurs attribuent tous la même étiquette, car l'accord attendu par
    hasard vaut alors 1 et le dénominateur s'annule. On le dit, plutôt que de
    publier un accord parfait là où la mesure ne s'applique pas.
    """
    if not annotations:
        return {"value": None, "na": True, "na_reason": "aucune annotation appariée"}

    total = len(annotations)
    observed = sum(1 for a, b in annotations if a == b) / total

    labels = {label for pair in annotations for label in pair}
    expected = 0.0
    for label in labels:
        first = sum(1 for a, _ in annotations if a == label) / total
        second = sum(1 for _, b in annotations if b == label) / total
        expected += first * second

    if math.isclose(expected, 1.0):
        return {
            "value": None,
            "na": True,
            "na_reason": (
                "accord attendu par hasard égal à 1 (une seule étiquette "
                "employée) : κ est indéfini"
            ),
            "observed_agreement": round(observed, 4),
            "pairs": total,
        }

    return {
        "value": round((observed - expected) / (1 - expected), 4),
        "observed_agreement": round(observed, 4),
        "expected_agreement": round(expected, 4),
        "pairs": total,
        "labels": sorted(str(label) for label in labels),
    }
