"""
GOV-AI 2.0 — F05 · Comparer deux configurations sans biais expérimental.

Intervalles de confiance par bootstrap apparié, randomisation par blocs de
l'ordre des configurations, et verdict explicite « non concluant ».

Registre d'actions : **F05** (comparer sans biais expérimental), en appui des
garde-fous de présélection du plan.

## Pourquoi apparié

Les configurations sont évaluées sur **les mêmes questions**. Comparer leurs
moyennes globales jette l'information la plus utile : qu'une question soit
difficile pour les deux configurations ne dit rien de leur écart. Le bootstrap
apparié rééchantillonne les **questions**, en conservant pour chacune les deux
mesures côte à côte, et estime la distribution de l'écart lui-même. Sur
26 questions, l'écart-type de la différence appariée est typiquement deux à
trois fois plus petit que celui d'une comparaison non appariée.

## Pourquoi « non concluant » est un verdict

Le plan le prescrit : « Si l'intervalle de différence traverse la marge,
résultat inconclusif plutôt que victoire. » Trois verdicts sont donc rendus, et
non deux :

  - **non_regression** : tout l'intervalle reste dans la marge tolérée ;
  - **regression** : tout l'intervalle est au-delà de la marge ;
  - **non_concluant** : l'intervalle traverse la marge.

Avec 26 questions, « non concluant » est l'issue la plus fréquente, et c'est
une information : elle dit que le jeu ne suffit pas à trancher, non que les
configurations sont équivalentes.

## Ce que ce module refuse de faire

Il ne soustrait pas deux médianes de latence. Le plan l'interdit
explicitement — « pas de soustraction de médianes B3/B4 » — car la différence
des médianes n'est pas la médiane des différences, et seule la seconde se
rapporte à un écart par question. `compare_paired` travaille donc sur les
différences par question, y compris pour les latences.
"""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

#: Graine par défaut. Le plan demande un « ordre randomisé reproductible » :
#: une randomisation non reproductible interdit de rejouer la campagne, et une
#: absence de randomisation laisse l'ordre d'exécution se confondre avec l'effet
#: mesuré (le premier essai paie le chargement des modèles).
DEFAULT_SEED = 20261122

#: Nombre de rééchantillonnages. 10 000 stabilise les bornes d'un IC à 95 %
#: à la troisième décimale pour des effectifs de quelques dizaines.
DEFAULT_RESAMPLES = 10_000


@dataclass
class PairedComparison:
    """Résultat d'une comparaison appariée entre deux configurations."""
    metric: str
    baseline_name: str
    variant_name: str
    n_pairs: int
    baseline_mean: Optional[float]
    variant_mean: Optional[float]
    mean_difference: Optional[float]
    median_difference: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    confidence_level: float
    margin: Optional[float]
    verdict: str
    higher_is_better: bool
    excluded_pairs: int = 0
    per_group: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline": self.baseline_name,
            "variant": self.variant_name,
            "n_pairs": self.n_pairs,
            "excluded_pairs": self.excluded_pairs,
            "baseline_mean": self.baseline_mean,
            "variant_mean": self.variant_mean,
            "mean_difference": self.mean_difference,
            "median_difference": self.median_difference,
            "ci": {
                "low": self.ci_low,
                "high": self.ci_high,
                "level": self.confidence_level,
                "method": "bootstrap apparié sur les questions",
            },
            "margin": self.margin,
            "higher_is_better": self.higher_is_better,
            "verdict": self.verdict,
            "per_group": self.per_group,
            "note": self.note,
        }


def compare_paired(
    *,
    metric: str,
    baseline: dict[str, Optional[float]],
    variant: dict[str, Optional[float]],
    baseline_name: str = "reference",
    variant_name: str = "variante",
    margin: Optional[float] = None,
    higher_is_better: bool = True,
    confidence_level: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    groups: Optional[dict[str, str]] = None,
) -> PairedComparison:
    """
    Compare deux configurations mesurées sur les mêmes questions.

    `baseline` et `variant` associent un identifiant de question à sa mesure.
    Seules les questions présentes et mesurées **des deux côtés** entrent dans
    la comparaison : une question en échec d'un seul côté n'a pas de différence
    appariée, et la compter zéro inventerait une égalité.

    `margin` est la perte maximale tolérée, exprimée positivement (0.02 pour le
    garde-fou du plan sur le MRR). Elle doit être fixée **avant** la mesure :
    `decide_verdict` ne la calcule jamais à partir des données.

    `groups` permet un regroupement thématique (langue, domaine) : le plan
    demande « bootstrap apparié et regroupement thématique », pour qu'un gain
    moyen ne masque pas une perte sur une famille de textes.
    """
    pairs: list[tuple[str, float]] = []
    excluded = 0
    for key in sorted(set(baseline) | set(variant)):
        left, right = baseline.get(key), variant.get(key)
        if left is None or right is None:
            excluded += 1
            continue
        pairs.append((key, right - left))

    if not pairs:
        return PairedComparison(
            metric=metric, baseline_name=baseline_name, variant_name=variant_name,
            n_pairs=0, baseline_mean=None, variant_mean=None, mean_difference=None,
            median_difference=None, ci_low=None, ci_high=None,
            confidence_level=confidence_level, margin=margin,
            verdict="non_mesurable", higher_is_better=higher_is_better,
            excluded_pairs=excluded,
            note="aucune question mesurée des deux côtés : aucun écart apparié",
        )

    differences = [difference for _, difference in pairs]
    keys = [key for key, _ in pairs]
    low, high = bootstrap_ci(
        differences, confidence_level=confidence_level, resamples=resamples, seed=seed
    )

    comparison = PairedComparison(
        metric=metric,
        baseline_name=baseline_name,
        variant_name=variant_name,
        n_pairs=len(pairs),
        baseline_mean=round(statistics.fmean(
            baseline[key] for key in keys if baseline.get(key) is not None
        ), 6),
        variant_mean=round(statistics.fmean(
            variant[key] for key in keys if variant.get(key) is not None
        ), 6),
        mean_difference=round(statistics.fmean(differences), 6),
        median_difference=round(statistics.median(differences), 6),
        ci_low=round(low, 6),
        ci_high=round(high, 6),
        confidence_level=confidence_level,
        margin=margin,
        verdict=decide_verdict(low, high, margin, higher_is_better),
        higher_is_better=higher_is_better,
        excluded_pairs=excluded,
        note=(
            "Écart calculé question par question, puis rééchantillonné. "
            "Ce n'est pas la différence de deux agrégats : la différence des "
            "médianes n'est pas la médiane des différences."
        ),
    )

    if groups:
        comparison.per_group = _compare_by_group(
            pairs, baseline, variant, groups, margin, higher_is_better,
            confidence_level, resamples, seed,
        )
    return comparison


def bootstrap_ci(
    values: Sequence[float],
    confidence_level: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    statistic: Callable[[Sequence[float]], float] = statistics.fmean,
) -> tuple[float, float]:
    """
    Intervalle de confiance par percentiles du bootstrap.

    La graine est fixée : deux exécutions du même rapport doivent publier les
    mêmes bornes, sans quoi la comparaison de deux rapports devient douteuse
    pour une raison étrangère au système mesuré.
    """
    if not values:
        return (float("nan"), float("nan"))
    if len(values) == 1:
        single = float(values[0])
        return (single, single)

    generator = random.Random(seed)
    size = len(values)
    estimates: list[float] = []
    for _ in range(resamples):
        sample = [values[generator.randrange(size)] for _ in range(size)]
        estimates.append(statistic(sample))
    estimates.sort()

    alpha = (1.0 - confidence_level) / 2.0
    low_index = max(0, min(len(estimates) - 1, int(alpha * len(estimates))))
    high_index = max(0, min(len(estimates) - 1, int((1.0 - alpha) * len(estimates))))
    return (estimates[low_index], estimates[high_index])


def decide_verdict(
    ci_low: float,
    ci_high: float,
    margin: Optional[float],
    higher_is_better: bool,
) -> str:
    """
    Verdict d'après la position de l'intervalle par rapport à la marge.

    Sans marge, seul le signe est tranché : « amelioration », « degradation »
    ou « ecart_non_significatif » si l'intervalle contient zéro.

    Avec marge, les trois verdicts du plan s'appliquent. La marge est toujours
    donnée positivement ; pour une métriqué où plus petit vaut mieux (latence),
    la tolérance porte sur une hausse.
    """
    if margin is None:
        if ci_low > 0:
            return "amelioration" if higher_is_better else "degradation"
        if ci_high < 0:
            return "degradation" if higher_is_better else "amelioration"
        return "ecart_non_significatif"

    tolerance = -abs(margin) if higher_is_better else abs(margin)

    if higher_is_better:
        if ci_low >= tolerance:
            return "non_regression"
        if ci_high < tolerance:
            return "regression"
    else:
        if ci_high <= tolerance:
            return "non_regression"
        if ci_low > tolerance:
            return "regression"
    return "non_concluant"


def _compare_by_group(
    pairs: list[tuple[str, float]],
    baseline: dict[str, Optional[float]],
    variant: dict[str, Optional[float]],
    groups: dict[str, str],
    margin: Optional[float],
    higher_is_better: bool,
    confidence_level: float,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """
    Même comparaison, par groupe thématique.

    Un intervalle par groupe de trois questions n'a aucune portée : le compte
    accompagne donc chaque verdict, et les groupes de moins de cinq paires
    portent un avertissement explicite plutôt qu'un verdict net.
    """
    by_group: dict[str, list[float]] = {}
    for key, difference in pairs:
        by_group.setdefault(groups.get(key, "non_groupe"), []).append(difference)

    result: dict[str, Any] = {}
    for name, differences in sorted(by_group.items()):
        low, high = bootstrap_ci(
            differences, confidence_level=confidence_level, resamples=resamples, seed=seed
        )
        entry: dict[str, Any] = {
            "n_pairs": len(differences),
            "mean_difference": round(statistics.fmean(differences), 6),
            "ci": {"low": round(low, 6), "high": round(high, 6)},
            "verdict": decide_verdict(low, high, margin, higher_is_better),
        }
        if len(differences) < 5:
            entry["avertissement"] = (
                f"{len(differences)} paires seulement : l'intervalle n'a pas de "
                "portée, le verdict est indicatif"
            )
        result[name] = entry
    return result


# ── Randomisation de l'ordre d'exécution ──────────────────────────────────────

def block_randomized_order(
    configurations: Sequence[str],
    repetitions: int,
    seed: int = DEFAULT_SEED,
) -> list[tuple[int, str]]:
    """
    Ordre d'exécution randomisé par blocs, reproductible.

    Chaque bloc contient exactement une fois chaque configuration, dans un
    ordre tiré au hasard. Cela neutralise la dérive temporelle — chauffe du
    processeur, pression mémoire croissante, cache qui se remplit — qui, sans
    blocs, s'ajouterait tout entière à la configuration exécutée en dernier.

    Renvoie une liste de couples (numéro de bloc, configuration).
    """
    generator = random.Random(seed)
    order: list[tuple[int, str]] = []
    for block in range(repetitions):
        shuffled = list(configurations)
        generator.shuffle(shuffled)
        order.extend((block, configuration) for configuration in shuffled)
    return order


def split_cold_warm(
    measurements: Sequence[dict[str, Any]],
    cold_key: str = "cold",
) -> dict[str, list[dict[str, Any]]]:
    """
    Sépare essais froids et chauds.

    Le plan l'exige : « répétitions chaudes distinctes des essais froids ». Un
    essai froid de cette machine inclut 44 s de chargement de poids et 23 s de
    chargement du cross-encoder ; mélangé à des essais chauds, il déplace la
    médiane sans décrire aucune des deux situations.
    """
    cold = [m for m in measurements if m.get(cold_key)]
    warm = [m for m in measurements if not m.get(cold_key)]
    return {"froids": cold, "chauds": warm}
