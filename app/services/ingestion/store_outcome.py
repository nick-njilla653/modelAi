"""
GOV-AI 2.0 — issue d'une écriture ou d'une suppression, stockage par stockage.

Registre d'actions : **I01** (rendre les succès partiels explicites).

## Le défaut que ce module corrige

Un document ingéré doit atteindre quatre stockages : PostgreSQL pour le texte,
Milvus pour les vecteurs, Elasticsearch pour l'index lexical, Neo4j pour le
graphe. L'ingestion les écrivait l'un après l'autre sans vérifier ce que chacun
avait réellement accepté, puis répondait `status: "completed"`.

Trois conséquences constatées sur la pile réelle :

  — sans service d'embedding configuré, l'indexation sortait sur un simple
    avertissement de journal ; le document était enregistré dans PostgreSQL,
    absent de Milvus et d'Elasticsearch, et déclaré ingéré. Il n'était
    retrouvable par aucune recherche, sans que rien ne le signale ;
  — `insert_chunks` et `bulk_index_chunks` rendent le nombre d'entrées
    écrites ; ce nombre n'était pas comparé à celui attendu, si bien qu'une
    écriture partielle ne se distinguait pas d'une écriture complète ;
  — la route de suppression annonçait `status: "deleted"` alors que sa requête
    Elasticsearch, portant sur un champ inexistant (`doc_id.keyword` quand le
    mapping déclare `doc_id`), ne supprimait rien. Quatre chunks de documents
    supprimés en août restaient interrogeables par BM25 trois mois plus tard.

Le point commun n'est pas la panne : c'est qu'elle est **silencieuse**. Ce
module ne rend pas les écritures plus fiables ; il rend leur issue visible, et
interdit d'appeler « complet » ce qui ne l'est pas.

## Pourquoi « inconnu » n'est pas « réussi »

Un stockage peut ne rendre aucun compte exploitable. C'est la même situation
que les mesures non mesurables du lot L1 : un manque n'est pas un zéro, et
ici une absence de confirmation n'est pas une confirmation. `INCONNU` existe
donc comme issue propre, et empêche le verdict d'ensemble d'être « complet » —
le doute est reporté, non arrondi au succès.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class StoreName(str, Enum):
    """Stockages qu'une ingestion ou une suppression doit atteindre."""

    POSTGRES = "postgresql"
    MILVUS = "milvus"
    ELASTICSEARCH = "elasticsearch"
    GRAPH = "graphe"


class WriteStatus(str, Enum):
    """
    Issue d'une opération sur un stockage.

    L'ordre des valeurs n'a pas de sens ; c'est leur disjonction qui compte.
    Confondre `ECHEC` et `PARTIEL` ferait réessayer une opération déjà à
    moitié faite ; confondre `INCONNU` et `COMPLET` ferait tenir une absence
    de preuve pour une preuve.
    """

    COMPLET = "complet"
    PARTIEL = "partiel"
    ECHEC = "echec"
    INCONNU = "inconnu"
    NON_SOLLICITE = "non_sollicite"


@dataclass
class StoreWrite:
    """
    Ce qu'un stockage a réellement accepté, rapporté au nombre attendu.

    `expected` vient de la source de vérité : le nombre de chunks à écrire pour
    une ingestion, le nombre de chunks connus de PostgreSQL pour une
    suppression. Sans ce point de comparaison, « 0 supprimé » se lit comme un
    succès — c'est exactement ainsi que le défaut d'Elasticsearch a tenu trois
    mois.

    `written` est ce que le stockage confirme. `None` signifie qu'il n'a rien
    confirmé : l'issue est alors `INCONNU`, jamais `COMPLET`.
    """

    store: StoreName
    expected: int
    written: Optional[int] = None
    error: Optional[str] = None
    required: bool = True
    skipped_reason: Optional[str] = None

    @property
    def status(self) -> WriteStatus:
        if self.skipped_reason is not None:
            return WriteStatus.NON_SOLLICITE
        if self.error is not None:
            # Une erreur accompagnée d'écritures partielles reste un échec de
            # l'opération : le stockage est dans un état que personne n'a
            # voulu, et c'est cela qu'il faut rapporter.
            return WriteStatus.ECHEC
        if self.written is None:
            return WriteStatus.INCONNU
        if self.written == self.expected:
            return WriteStatus.COMPLET
        return WriteStatus.PARTIEL

    @property
    def shortfall(self) -> Optional[int]:
        """Nombre d'entrées manquantes, ou None si la question n'a pas de sens."""
        if self.written is None or self.status is WriteStatus.NON_SOLLICITE:
            return None
        return max(self.expected - self.written, 0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "stockage": self.store.value,
            "statut": self.status.value,
            "attendu": self.expected,
            "ecrit": self.written,
            "manquant": self.shortfall,
            "erreur": self.error,
            "motif_non_sollicite": self.skipped_reason,
        }


@dataclass
class StoreOutcome:
    """
    Issue d'ensemble d'une opération multi-stockages.

    Le verdict n'est pas une moyenne : il est déterminé par le pire stockage
    **requis**. Un stockage facultatif en échec — le graphe, dont l'absence
    dégrade les réponses sans les fausser — n'empêche pas l'opération d'être
    complète, mais il est rapporté.
    """

    operation: str
    writes: list[StoreWrite] = field(default_factory=list)

    def add(self, write: StoreWrite) -> StoreWrite:
        self.writes.append(write)
        return write

    def get(self, store: StoreName) -> Optional[StoreWrite]:
        for write in self.writes:
            if write.store is store:
                return write
        return None

    @property
    def required_writes(self) -> list[StoreWrite]:
        return [w for w in self.writes if w.required]

    @property
    def status(self) -> WriteStatus:
        required = self.required_writes
        if not required:
            return WriteStatus.INCONNU
        statuses = {w.status for w in required}
        if WriteStatus.ECHEC in statuses:
            return WriteStatus.ECHEC
        if WriteStatus.NON_SOLLICITE in statuses:
            # Un stockage requis que l'on n'a pas même tenté d'écrire : le
            # résultat est incomplet, et le dire « partiel » serait exact mais
            # insuffisant — c'est un échec de l'opération telle que demandée.
            return WriteStatus.ECHEC
        if statuses == {WriteStatus.COMPLET}:
            return WriteStatus.COMPLET
        if WriteStatus.PARTIEL in statuses:
            return WriteStatus.PARTIEL
        return WriteStatus.INCONNU

    @property
    def complete(self) -> bool:
        return self.status is WriteStatus.COMPLET

    def failures(self) -> list[StoreWrite]:
        """Stockages dont l'issue n'est pas un succès complet, requis d'abord."""
        incomplete = [w for w in self.writes if w.status is not WriteStatus.COMPLET]
        return sorted(incomplete, key=lambda w: (not w.required, w.store.value))

    def message(self) -> str:
        """
        Phrase destinée à l'interface et au journal d'ingestion.

        Elle nomme le stockage et le manque, parce qu'un message qui dit
        seulement « échec partiel » n'indique ni quoi réessayer ni ce qui est
        déjà écrit. La validation demandée par l'action I01 est qu'il soit
        exploitable, pas qu'il soit court.
        """
        if self.complete:
            # Le plus grand attendu, non celui du premier stockage : lors d'une
            # purge d'orphelin les attendus diffèrent légitimement d'un
            # stockage à l'autre (PostgreSQL 0, Elasticsearch 2), et prendre le
            # premier annonçait « 0 entrées » pour une purge de deux entrées.
            total = max((w.expected for w in self.required_writes), default=0)
            phrase = f"{self.operation} : {total} entrées dans tous les stockages requis."
            # Un stockage facultatif en échec n'invalide pas l'opération, mais
            # le taire reviendrait à ce que ce module interdit : une issue
            # complète annoncée alors qu'une partie n'a pas abouti. Le graphe
            # absent dégrade les réponses, et l'exploitant doit le savoir.
            optional_failures = [w for w in self.failures() if not w.required]
            if optional_failures:
                detail = " ; ".join(
                    f"{w.store.value} {w.status.value}"
                    + (f" ({w.error})" if w.error else "")
                    for w in optional_failures
                )
                phrase += f" Stockage facultatif non abouti : {detail}."
            return phrase

        parts: list[str] = []
        for write in self.failures():
            label = write.store.value
            if write.status is WriteStatus.NON_SOLLICITE:
                parts.append(f"{label} non sollicité ({write.skipped_reason})")
            elif write.status is WriteStatus.ECHEC:
                parts.append(f"{label} en échec ({write.error})")
            elif write.status is WriteStatus.INCONNU:
                parts.append(f"{label} sans confirmation")
            else:
                parts.append(f"{label} {write.written}/{write.expected}")
            if not write.required:
                parts[-1] += " (facultatif)"
        return f"{self.operation} {self.status.value} : " + " ; ".join(parts)

    def warnings(self) -> list[str]:
        """
        Avertissements à joindre à la réponse de l'API.

        Un stockage facultatif en échec en produit un, lui aussi : l'opération
        reste complète, mais l'exploitant doit l'apprendre autrement qu'en
        lisant les journaux. C'est le sens de la validation demandée par
        l'action I01 — un message exploitable dans l'interface.
        """
        if not self.complete:
            return [self.message()]
        return [self.message()] if any(not w.required for w in self.failures()) else []

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "statut": self.status.value,
            "complet": self.complete,
            "message": self.message(),
            "stockages": [w.as_dict() for w in self.writes],
        }
