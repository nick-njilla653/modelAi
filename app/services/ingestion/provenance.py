"""
GOV-AI 2.0 — provenance d'un texte : ses dates, son empreinte, ses localisateurs.

Registre d'actions : **D04** (versionner les textes et la provenance).

## Ce que le modèle portait, et ce qu'il confondait

`Document` avait `date_document` — une chaîne, sans dire laquelle des quatre
dates elle porte —, `ingested_at`, `updated_at`, et un champ `version` valant
« 1.0 » pour tous les documents. Pas d'empreinte, pas de date d'accès, aucun
lien entre un texte et celui qu'il modifie.

Quatre dates se jouent, et les confondre fait dire au système des choses
fausses :

| Date | Ce qu'elle dit |
| --- | --- |
| `accessed_at` | quand le fichier a été obtenu de sa source |
| `ingested_at` | quand le système l'a traité |
| `promulgated_on` | quand l'acte a été pris |
| `applicable_from` | depuis quand il s'applique |

## L'inférence interdite

**L'actualité juridique d'un texte ne se déduit pas de son ingestion.** C'est
l'exigence explicite de l'action D04, et la confusion est facile : un document
ingéré hier paraît à jour, alors qu'il peut avoir été abrogé depuis dix ans.
Inversement, un texte ingéré il y a six mois peut être le droit en vigueur.

La date d'ingestion mesure le travail du système, pas l'état du droit. Ce
module refuse donc de rendre une « actualité » quand seule l'ingestion est
connue : `legal_status()` rend `inconnue`, et le dit, plutôt qu'une date qui
serait lue comme une garantie de fraîcheur.

## Page physique et page imprimée

Un PDF de code juridique commence par une page de garde, un sommaire, parfois
un avant-propos. La page 12 du fichier porte alors le numéro imprimé 8. Citer
« p. 12 » envoie le lecteur à la mauvaise page de l'ouvrage papier, et citer
« p. 8 » rend introuvable le passage dans le fichier.

Les deux sont donc conservées et nommées. Le localisateur publie la page
imprimée quand elle est connue — c'est celle que le lecteur cherche — et la
page physique entre parenthèses, pour que le passage reste retrouvable dans le
fichier.

## Deux articles 103

Le corpus contient deux codes pénaux. « art. 103 » désigne donc deux
dispositions différentes, et un localisateur qui omet le document est
ambigu — ce que `Locator.is_ambiguous` constate et ce que `cite()` empêche.
C'est le cas de validation que l'action D04 nomme.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional


class LegalStatus(str, Enum):
    """Ce que l'on sait de l'actualité juridique d'un texte."""

    #: Aucune date juridique connue. Le défaut, et il doit rester visible.
    INCONNUE = "inconnue"
    #: Promulgué, et applicable à la date demandée.
    EN_VIGUEUR = "en_vigueur"
    #: Promulgué, mais son entrée en vigueur est postérieure.
    PAS_ENCORE_APPLICABLE = "pas_encore_applicable"
    #: Modifié par un texte postérieur présent au corpus.
    MODIFIE = "modifie"


@dataclass(frozen=True)
class LegalDates:
    """
    Les quatre dates d'un texte, distinctes et nommées.

    Toutes facultatives : un acte scanné sans préambule lisible n'en livre
    aucune, et inventer une date serait pire que l'absence. `None` se lit
    « non établi », jamais « aujourd'hui ».
    """

    accessed_at: Optional[datetime] = None
    ingested_at: Optional[datetime] = None
    promulgated_on: Optional[date] = None
    applicable_from: Optional[date] = None

    @property
    def has_legal_date(self) -> bool:
        """Vrai si au moins une date **juridique** est connue."""
        return self.promulgated_on is not None or self.applicable_from is not None

    def legal_status(
        self, at: Optional[date] = None, amended_by: Optional[str] = None
    ) -> LegalStatus:
        """
        Statut juridique à une date, ou `INCONNUE`.

        **L'ingestion n'entre pas dans ce calcul.** Un document ingéré hier
        n'est pas pour autant en vigueur, et un texte ingéré il y a six mois
        peut l'être. Déduire l'un de l'autre est l'inférence que l'action D04
        interdit nommément.
        """
        if amended_by:
            return LegalStatus.MODIFIE
        if not self.has_legal_date:
            return LegalStatus.INCONNUE
        reference = at or datetime.now(timezone.utc).date()
        entry = self.applicable_from or self.promulgated_on
        if entry is not None and entry > reference:
            return LegalStatus.PAS_ENCORE_APPLICABLE
        return LegalStatus.EN_VIGUEUR

    def describe(self) -> str:
        """
        Phrase d'affichage, qui ne promet que ce qui est établi.

        Quand aucune date juridique n'est connue, elle le dit et nomme la date
        d'ingestion pour ce qu'elle est — un fait sur le système, pas sur le
        droit.
        """
        if self.has_legal_date:
            parts = []
            if self.promulgated_on:
                parts.append(f"pris le {self.promulgated_on.isoformat()}")
            if self.applicable_from and self.applicable_from != self.promulgated_on:
                parts.append(f"applicable depuis le {self.applicable_from.isoformat()}")
            return ", ".join(parts)
        if self.ingested_at:
            return (
                "aucune date juridique établie pour ce texte ; "
                f"versé au corpus le {self.ingested_at.date().isoformat()} "
                "(date de traitement, qui ne dit rien de son actualité)"
            )
        return "aucune date établie"

    def as_dict(self) -> dict[str, Any]:
        return {
            "accede_le": self.accessed_at.isoformat() if self.accessed_at else None,
            "ingere_le": self.ingested_at.isoformat() if self.ingested_at else None,
            "pris_le": self.promulgated_on.isoformat() if self.promulgated_on else None,
            "applicable_depuis": (
                self.applicable_from.isoformat() if self.applicable_from else None
            ),
            "actualite_juridique": self.legal_status().value,
        }


@dataclass(frozen=True)
class Locator:
    """
    De quoi retrouver un passage, dans l'ouvrage comme dans le fichier.

    `physical_page` est la page du fichier, `printed_page` le numéro imprimé
    sur la page. Les deux diffèrent dès qu'un PDF comporte une page de garde
    ou un sommaire, et les confondre envoie le lecteur au mauvais endroit.
    """

    doc_title: str
    doc_id: Optional[str] = None
    article: Optional[str] = None
    physical_page: Optional[int] = None
    printed_page: Optional[int] = None

    @property
    def is_ambiguous(self) -> bool:
        """
        Vrai si le localisateur ne suffit pas à désigner une disposition.

        Un numéro d'article sans document en est l'exemple : le corpus
        contient deux codes pénaux, et « art. 103 » y désigne deux
        dispositions différentes.
        """
        return bool(self.article) and not self.doc_title

    def cite(self) -> str:
        """
        Référence citable, jamais ambiguë.

        Le document vient toujours en premier : c'est lui qui donne son sens
        au numéro d'article. La page imprimée est publiée quand elle est
        connue — c'est celle que le lecteur cherche dans l'ouvrage — et la
        page du fichier la suit entre parenthèses, pour que le passage reste
        retrouvable dans le PDF.
        """
        if self.is_ambiguous:
            raise ValueError(
                "localisateur ambigu : un numéro d'article sans document ne "
                "désigne pas une disposition"
            )
        parts = [self.doc_title] if self.doc_title else []
        if self.article:
            parts.append(self.article)
        if self.printed_page is not None:
            page = f"p. {self.printed_page}"
            if self.physical_page is not None and self.physical_page != self.printed_page:
                page += f" (page {self.physical_page} du fichier)"
            parts.append(page)
        elif self.physical_page is not None:
            # Page imprimée inconnue : on le dit, plutôt que de faire passer
            # la page du fichier pour celle de l'ouvrage.
            parts.append(f"page {self.physical_page} du fichier")
        return ", ".join(parts)

    def as_dict(self) -> dict[str, Any]:
        return {
            "document": self.doc_title,
            "document_id": self.doc_id,
            "article": self.article,
            "page_fichier": self.physical_page,
            "page_imprimee": self.printed_page,
            "reference": self.cite() if not self.is_ambiguous else None,
            "ambigu": self.is_ambiguous,
        }


def same_article_different_texts(locators: list[Locator]) -> list[str]:
    """
    Numéros d'article portés par plusieurs documents du lot.

    Sert au contrôle que l'action D04 demande : deux articles 103 dans deux
    codes doivent se distinguer. Ce qui est rendu est la liste des numéros
    concernés, afin qu'un échantillon puisse être audité.
    """
    par_numero: dict[str, set[str]] = {}
    for locator in locators:
        if not locator.article:
            continue
        par_numero.setdefault(locator.article, set()).add(locator.doc_title)
    return sorted(num for num, docs in par_numero.items() if len(docs) > 1)


# ── Empreinte ─────────────────────────────────────────────────────────────────

def file_digest(path: "str | Path", chunk_bytes: int = 1 << 20) -> str:
    """
    Empreinte SHA-256 d'un fichier, lue par tranches.

    Par tranches parce qu'un code scanné pèse plusieurs dizaines de
    mégaoctets : le charger entier pour le hacher doublerait la mémoire de
    l'ingestion sans rien gagner.

    L'empreinte est la seule identité qui survive au renommage et au
    déplacement. C'est ce qui a permis au registre d'identité du corpus de
    retrouver les noms d'origine de 547 documents après classement.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


# ── Page imprimée ─────────────────────────────────────────────────────────────

#: Numéro de page isolé, en tête ou en pied de page. Le motif exige que le
#: nombre soit seul sur sa ligne : un « 103 » pris au milieu du texte serait un
#: numéro d'article, pas une pagination.
_STANDALONE_PAGE = re.compile(r"^\s*[-–—\[(]?\s*(\d{1,4})\s*[-–—\])]?\s*$")

#: Formes explicites, qui lèvent l'ambiguïté quand elles sont présentes.
_LABELLED_PAGE = re.compile(
    r"\b(?:page|p\.)\s*(\d{1,4})\b|\b(\d{1,4})\s*/\s*\d{1,4}\b", re.IGNORECASE
)


def detect_printed_page(page_text: str, lines_scanned: int = 3) -> Optional[int]:
    """
    Numéro imprimé sur une page, s'il est lisible.

    Cherché dans les premières et dernières lignes seulement : une pagination
    vit en tête ou en pied, et balayer tout le corps ferait prendre un numéro
    d'article ou un montant pour une page.

    Rend `None` quand rien n'est lisible, ce qui est fréquent sur un scan. Le
    localisateur dit alors explicitement que la page affichée est celle du
    fichier — plutôt que de la faire passer pour celle de l'ouvrage.
    """
    if not page_text:
        return None
    lines = [line for line in page_text.splitlines() if line.strip()]
    if not lines:
        return None
    candidates = lines[:lines_scanned] + lines[-lines_scanned:]

    for line in candidates:
        labelled = _LABELLED_PAGE.search(line)
        if labelled:
            value = labelled.group(1) or labelled.group(2)
            if value:
                return int(value)
    for line in candidates:
        standalone = _STANDALONE_PAGE.match(line)
        if standalone:
            return int(standalone.group(1))
    return None


def page_offset(physical_page: int, printed_page: Optional[int]) -> Optional[int]:
    """
    Écart entre la page du fichier et la page imprimée.

    Constant sur la plupart des ouvrages : connaître l'écart permet de déduire
    la page imprimée des pages dont la pagination n'a pas été lue. L'outil ne
    l'applique pas automatiquement — un ouvrage à pagination multiple en
    serait faussé — mais l'expose pour qu'un audit d'échantillon le constate.
    """
    if printed_page is None:
        return None
    return physical_page - printed_page
