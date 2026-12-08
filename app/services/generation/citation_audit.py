"""
GOV-AI 2.0 — vérifier les citations de bout en bout.

Registre d'actions : **G02** (vérifier les citations de bout en bout).

## Ce qui était vérifié, et ce qui ne l'était pas

`_extract_citations` contrôlait deux choses, correctement : que le document
cité figure parmi les passages retrouvés, et que la page citée existe dans ces
passages ou dans l'ossature indexée. Une référence invérifiable était rendue
dans `unresolved`.

Deux manques, que l'action G02 nomme explicitement :

  — **le numéro d'article cité n'était jamais vérifié**. Seule la page était
    extraite de la référence. « [Source: CPP, art. 103, p. 12] » passait le
    contrôle dès lors que le document et la page existaient, même si le
    passage de cette page porte l'article 118. C'est le cas de validation
    « mauvais article, même document », et il passait inaperçu ;

  — **rien ne liait une assertion à son passage**. Les citations étaient
    attachées à la réponse entière. Une réponse de huit phrases portant deux
    citations justes était donc tenue pour ancrée, sans qu'on sache laquelle
    des huit reposait sur quoi — ni si une phrase affirmait quelque chose que
    le passage cité juste après ne soutient pas.

## Les trois degrés, qui ne valent pas la même chose

L'action demande de « différencier existence, page/article exacts et soutien
sémantique ». Les confondre fait passer pour vérifiée une citation qui ne l'est
qu'à moitié :

| Degré | Ce qui est établi | Ce qui ne l'est pas |
| --- | --- | --- |
| `document_absent` | rien | le document cité n'est pas dans le contexte |
| `document_seul` | le document existe | la page et l'article ne sont pas confirmés |
| `localisateur_exact` | document, page et article concordent | le passage soutient-il l'assertion ? |
| `soutenu` | le passage recoupe l'assertion | rien de plus : c'est un recoupement lexical |

Le dernier degré est nommé pour ce qu'il est. `assertion_overlap` mesure un
recoupement de mots entre l'assertion et le passage cité — pas une implication
logique. Le lot L1 a déjà renommé `faithfulness` en `context_bigram_overlap`
pour la même raison : un nom qui promet plus que la mesure ne donne finit par
être cité comme une garantie.

## Précision et couverture

L'action demande les deux. Elles répondent à des questions différentes :

  — **précision** : parmi les citations produites, combien tiennent ? Une
    précision élevée avec une seule citation sur dix assertions ne dit rien ;
  — **couverture** : parmi les assertions qui avancent un fait, combien
    portent une citation qui tient ? C'est elle qui attrape la réponse
    abondante et peu ancrée.

Publier la première sans la seconde récompenserait la prudence : un système qui
ne cite qu'une fois, sûrement, afficherait 100 %.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Optional

#: Référence citable, telle que le prompt l'impose au modèle.
CITATION_PATTERN = re.compile(r"\[(?:Source|Src|Ref)\s*:\s*([^\]]+?)\]", re.IGNORECASE)

#: Page dans une référence.
_PAGE_IN_REF = re.compile(r"\bp(?:age|\.|\b)\s*(\d+)", re.IGNORECASE)

#: Numéro d'article dans une référence ou un passage. Couvre « art. 103 »,
#: « article 103 bis », « Section 12-1 », et la forme anglaise.
_ARTICLE_IN_REF = re.compile(
    r"\b(?:art(?:icle)?s?|sec(?:tion)?s?)\.?\s*"
    # Le séparateur d'un numéro composé peut être espacé — « Section 12 - 1 »
    # se rencontre dans les textes mis en page. N'accepter que la forme collée
    # tronquait le numéro à « 12 », et deux dispositions distinctes se
    # confondaient.
    r"(\d{1,4}(?:\s*-\s*\d{1,4}|\s\d{1,4})?(?:\s*(?:bis|ter|quater))?)",
    re.IGNORECASE,
)

#: Fin de phrase. Volontairement simple : découper le français exactement
#: demanderait un analyseur, et une phrase mal coupée dégrade une mesure sans
#: la fausser — alors qu'un analyseur de plus serait une dépendance à entretenir.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀÂÄÉÈÊËÎÏÔÙÛÜÇ«\"])")

#: Mots trop fréquents pour qu'un recoupement sur eux signifie quoi que ce
#: soit. Une liste courte suffit : les mots pleins portent le signal.
_STOPWORDS = frozenset(
    """
    le la les un une des du de au aux et ou ni mais or car donc que qui quoi dont
    ce cet cette ces son sa ses leur leurs est sont etre été a ont avoir dans sur
    sous par pour avec sans selon entre vers chez il elle ils elles on nous vous
    se ne pas plus moins tres tout toute tous toutes meme aussi alors ainsi
    the of and or to in on at for with from is are be been has have this that
    """.split()
)

#: Un fait avancé se reconnaît à un élément vérifiable : un nombre, un délai,
#: un montant, une autorité. Une phrase qui n'en porte aucun — une transition,
#: une mise en garde — n'a pas à être citée, et l'exiger ferait chuter la
#: couverture sans qu'aucune assertion soit mal ancrée.
_FACTUAL_MARKERS = re.compile(
    r"("
    # Durées et quantités. « heures » et « semaines » manquaient à la première
    # rédaction, si bien qu'« une garde à vue de quarante-huit heures » n'était
    # pas tenue pour factuelle : la couverture s'effondrait justement sur les
    # assertions les plus importantes du corpus, les délais écrits en lettres.
    r"\d|\bheures?\b|\bjours?\b|\bsemaines?\b|\bmois\b|\bans?\b|"
    r"\bann[eé]es?\b|\bd[eé]lai|\bfrancs?\b|\bFCFA\b|\bmontant\b|"
    # Autorités et organes : « décerné par le juge d'instruction » avance un
    # fait vérifiable autant qu'un délai.
    r"\bautorit[eé]|\bminist|\bpr[eé]fet|\bmaire\b|\bdirecteur\b|"
    r"\bjuge\b|\bprocureur\b|\btribunal\b|\bcour\b|\bgreffe|"
    r"\bcommission\b|\bconseil\b|\bsecr[eé]taire\b|\bchef\b|"
    # Formes anglaises.
    r"\bhours?\b|\bdays?\b|\bweeks?\b|\bmonths?\b|\byears?\b|"
    r"\bdeadline\b|\bcourt\b|\bjudge\b|\bprosecutor\b"
    r")",
    re.IGNORECASE,
)

#: Seuil de recoupement au-delà duquel on dit l'assertion « soutenue ».
#: Choisi bas (un quart des mots pleins de l'assertion présents dans le
#: passage) parce qu'il s'agit d'un indice, non d'une preuve : au-dessus, une
#: reformulation fidèle serait comptée comme non soutenue.
SUPPORT_THRESHOLD = 0.25


class CitationLevel(str, Enum):
    """Degré de vérification d'une citation. L'ordre va du pire au meilleur."""

    DOCUMENT_ABSENT = "document_absent"
    DOCUMENT_SEUL = "document_seul"
    LOCALISATEUR_EXACT = "localisateur_exact"
    SOUTENU = "soutenu"

    @property
    def rank(self) -> int:
        return _LEVEL_RANKS[self]


_LEVEL_RANKS: dict[CitationLevel, int] = {
    CitationLevel.DOCUMENT_ABSENT: 0,
    CitationLevel.DOCUMENT_SEUL: 1,
    CitationLevel.LOCALISATEUR_EXACT: 2,
    CitationLevel.SOUTENU: 3,
}


@dataclass
class CitedPassage:
    """Un passage du contexte, tel que l'audit en a besoin."""

    chunk_id: str
    source: str
    content: str
    page: Optional[int] = None
    article_ref: Optional[str] = None


@dataclass
class CitationCheck:
    """Issue de la vérification d'une référence citée."""

    raw_reference: str
    level: CitationLevel
    cited_source: str
    cited_page: Optional[int] = None
    cited_article: Optional[str] = None
    chunk_id: Optional[str] = None
    #: Ce que le passage dit réellement, quand il contredit la référence.
    observed_page: Optional[int] = None
    observed_article: Optional[str] = None
    assertion_overlap: Optional[float] = None
    mismatch: Optional[str] = None

    @property
    def holds(self) -> bool:
        """Une citation « tient » dès que son localisateur concorde."""
        return self.level.rank >= CitationLevel.LOCALISATEUR_EXACT.rank

    def as_dict(self) -> dict[str, Any]:
        return {
            "reference": self.raw_reference,
            "degre": self.level.value,
            "tient": self.holds,
            "document_cite": self.cited_source,
            "page_citee": self.cited_page,
            "article_cite": self.cited_article,
            "page_observee": self.observed_page,
            "article_observe": self.observed_article,
            "recoupement_assertion": self.assertion_overlap,
            "ecart": self.mismatch,
            "chunk_id": self.chunk_id,
        }


@dataclass
class AssertionAudit:
    """Une assertion de la réponse, et les citations qui la suivent."""

    text: str
    is_factual: bool
    citations: list[CitationCheck] = field(default_factory=list)

    @property
    def is_grounded(self) -> bool:
        """Ancrée si au moins une citation tient."""
        return any(c.holds for c in self.citations)

    @property
    def is_supported(self) -> bool:
        """Soutenue si au moins une citation atteint le degré « soutenu »."""
        return any(c.level is CitationLevel.SOUTENU for c in self.citations)

    def as_dict(self) -> dict[str, Any]:
        return {
            "assertion": self.text[:300],
            "avance_un_fait": self.is_factual,
            "ancree": self.is_grounded,
            "soutenue": self.is_supported,
            "citations": [c.as_dict() for c in self.citations],
        }


# ── Normalisation ─────────────────────────────────────────────────────────────

def _fold(text: str) -> str:
    """Minuscule sans accents, pour comparer des mots sans les confondre."""
    decomposed = unicodedata.normalize("NFD", text or "")
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn").lower()


def normalize_source(name: str) -> str:
    """Nom de document comparable : sans extension, sans ponctuation."""
    folded = _fold(name).strip()
    for extension in (".pdf", ".txt", ".docx", ".doc", ".html", ".md"):
        if folded.endswith(extension):
            folded = folded[: -len(extension)]
            break
    return re.sub(r"[^a-z0-9]+", " ", folded).strip()


def sources_match(cited: str, actual: str) -> bool:
    """Vrai si la référence désigne bien ce document, variantes tolérées."""
    if not cited or not actual:
        return False
    if cited == actual:
        return True
    if len(cited) < 4 or len(actual) < 4:
        # Un fragment de trois caractères se retrouve partout : la
        # correspondance serait dégénérée.
        return False
    return cited in actual or actual in cited


def normalize_article(reference: str) -> Optional[str]:
    """
    Numéro d'article d'une référence, sous forme comparable.

    « art. 103 bis », « Article 103 BIS » et « ARTICLE 103bis » donnent tous
    « 103 bis » : la même disposition écrite de trois façons ne doit pas
    compter pour trois écarts.
    """
    match = _ARTICLE_IN_REF.search(reference or "")
    if not match:
        return None
    number = re.sub(r"\s+", " ", match.group(1)).strip().lower()
    return re.sub(r"\s*-\s*", "-", number)


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", _fold(text))
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def assertion_overlap(assertion: str, passage: str) -> float:
    """
    Part des mots pleins de l'assertion que le passage cité contient.

    **Un indice lexical, pas une implication.** Un passage peut contenir tous
    les mots d'une assertion et dire le contraire ; une reformulation fidèle
    peut n'en partager aucun. Le nom de la fonction dit ce qu'elle mesure, et
    le degré qu'elle alimente s'appelle « soutenu » et non « vérifié ».
    """
    needles = _content_words(assertion)
    if not needles:
        return 0.0
    haystack = _content_words(passage)
    return round(len(needles & haystack) / len(needles), 4)


def split_assertions(answer: str) -> list[str]:
    """
    Découpe une réponse en assertions, citations comprises.

    Les listes à puces comptent pour autant d'assertions : une énumération de
    cinq conditions avance cinq faits, et les fondre en une phrase ferait
    passer un seul ancrage pour cinq.
    """
    if not answer:
        return []
    chunks: list[str] = []
    for line in answer.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        # Une puce ou un numéro de liste ouvre une assertion.
        if re.match(r"^(?:[-*•]|\d+[.)])\s+", stripped):
            chunks.append(stripped)
            continue
        chunks.extend(part for part in _SENTENCE_SPLIT.split(stripped) if part.strip())
    return [c.strip() for c in chunks if c.strip()]


def is_factual(assertion: str) -> bool:
    """Vrai si l'assertion avance un élément vérifiable."""
    return bool(_FACTUAL_MARKERS.search(assertion or ""))


# ── Vérification ──────────────────────────────────────────────────────────────

def check_reference(
    raw_reference: str,
    assertion: str,
    passages: Iterable[CitedPassage],
    index_pages: Optional[dict[str, set[int]]] = None,
) -> CitationCheck:
    """
    Vérifie une référence citée, et rend son degré.

    L'ordre des contrôles est celui des degrés : document, puis localisateur,
    puis soutien. Chacun suppose le précédent — vérifier le soutien d'une
    citation dont le document n'existe pas n'aurait aucun sens, et rendrait un
    recoupement qu'on prendrait pour une garantie.
    """
    cited_source = raw_reference.split(",")[0].strip()
    normalized = normalize_source(cited_source)
    page_match = _PAGE_IN_REF.search(raw_reference)
    cited_page = int(page_match.group(1)) if page_match else None
    # L'article est cherché après la virgule : « Code pénal 1967, art. 103 »
    # ne doit pas livrer « 1967 » comme numéro d'article.
    after_source = raw_reference[len(cited_source):]
    cited_article = normalize_article(after_source)

    check = CitationCheck(
        raw_reference=raw_reference,
        level=CitationLevel.DOCUMENT_ABSENT,
        cited_source=cited_source,
        cited_page=cited_page,
        cited_article=cited_article,
    )

    candidates = [
        p for p in passages if sources_match(normalized, normalize_source(p.source))
    ]
    if not candidates:
        check.mismatch = "document cité absent du contexte fourni"
        return check

    check.level = CitationLevel.DOCUMENT_SEUL

    # ── Page ──
    if cited_page is not None:
        on_page = [p for p in candidates if p.page == cited_page]
        if on_page:
            candidates = on_page
        elif index_pages and any(
            sources_match(normalized, normalize_source(source)) and cited_page in pages
            for source, pages in index_pages.items()
        ):
            # Page attestée par l'ossature indexée : la référence est exacte,
            # mais aucun extrait ne l'accompagne. Le localisateur concorde ;
            # le soutien, lui, ne peut pas être établi.
            check.level = CitationLevel.LOCALISATEUR_EXACT
            check.mismatch = "page attestée par l'index, sans extrait pour l'appuyer"
            return check
        else:
            check.observed_page = candidates[0].page
            check.mismatch = (
                f"page {cited_page} absente du contexte "
                f"(extraits disponibles : page {candidates[0].page})"
            )
            return check

    # ── Article ──
    # Le manque que G02 nomme : il n'était pas contrôlé du tout.
    if cited_article is not None:
        matching = [
            p
            for p in candidates
            if _article_attested(cited_article, p)
        ]
        if matching:
            candidates = matching
        else:
            observed = next(
                (normalize_article(p.article_ref or "") for p in candidates if p.article_ref),
                None,
            )
            check.observed_article = observed
            check.mismatch = (
                f"article {cited_article} absent du passage"
                + (f" (le passage porte l'article {observed})" if observed else "")
            )
            return check

    check.level = CitationLevel.LOCALISATEUR_EXACT
    chosen = candidates[0]
    check.chunk_id = chosen.chunk_id

    # ── Soutien ──
    overlap = assertion_overlap(assertion, chosen.content)
    check.assertion_overlap = overlap
    if overlap >= SUPPORT_THRESHOLD:
        check.level = CitationLevel.SOUTENU
    else:
        check.mismatch = (
            f"le passage cité recoupe peu l'assertion ({overlap:.0%} des mots pleins)"
        )
    return check


def _article_attested(cited_article: str, passage: CitedPassage) -> bool:
    """
    Vrai si le passage porte bien l'article cité.

    Deux sources concordantes : la référence extraite à l'ingestion
    (`article_ref`, qui fait foi) et le texte du passage lui-même — un passage
    peut citer l'article qu'il modifie sans que l'ingestion l'ait relevé.
    """
    if passage.article_ref and normalize_article(passage.article_ref) == cited_article:
        return True
    for match in _ARTICLE_IN_REF.finditer(passage.content or ""):
        if normalize_article(match.group(0)) == cited_article:
            return True
    return False


def audit_answer(
    answer: str,
    passages: Iterable[CitedPassage],
    index_pages: Optional[dict[str, set[int]]] = None,
) -> list[AssertionAudit]:
    """
    Lie chaque assertion de la réponse aux citations qui la suivent.

    Une citation appartient à l'assertion **dans laquelle elle figure** : la
    convention du prompt est que la référence suit l'affirmation qu'elle
    appuie. Une assertion sans citation reste donc sans citation, ce qui est
    précisément ce que la couverture doit compter.
    """
    passages = list(passages)
    audits: list[AssertionAudit] = []
    for sentence in split_assertions(answer):
        references = [m.group(1).strip() for m in CITATION_PATTERN.finditer(sentence)]
        # L'assertion est jugée sur son texte débarrassé de ses références :
        # « Source », « p. » et le nom du document gonfleraient le recoupement
        # sans rien dire du fond.
        bare = CITATION_PATTERN.sub(" ", sentence)
        audits.append(
            AssertionAudit(
                text=sentence,
                is_factual=is_factual(bare),
                citations=[
                    check_reference(reference, bare, passages, index_pages)
                    for reference in references
                ],
            )
        )
    return audits


def summarize(audits: list[AssertionAudit]) -> dict[str, Any]:
    """
    Précision et couverture des citations, avec leurs dénominateurs nommés.

    Les deux sont publiées ensemble. Publier la précision seule récompenserait
    la prudence : un système qui ne cite qu'une fois, sûrement, afficherait
    100 % tout en laissant sept affirmations sur huit sans source.
    """
    all_checks = [c for a in audits for c in a.citations]
    holding = [c for c in all_checks if c.holds]
    supported = [c for c in all_checks if c.level is CitationLevel.SOUTENU]
    factual = [a for a in audits if a.is_factual]
    grounded = [a for a in factual if a.is_grounded]

    def _rate(numerator: int, denominator: int) -> Optional[float]:
        # Pas de taux sans dénominateur : 0 % sur zéro citation se lirait comme
        # un résultat, alors qu'il n'y a rien à mesurer.
        return round(numerator / denominator, 4) if denominator else None

    by_level: dict[str, int] = {level.value: 0 for level in CitationLevel}
    for check in all_checks:
        by_level[check.level.value] += 1

    return {
        "assertions": len(audits),
        "assertions_factuelles": len(factual),
        "assertions_ancrees": len(grounded),
        "citations": len(all_checks),
        "citations_qui_tiennent": len(holding),
        "citations_soutenues": len(supported),
        "precision_citations": _rate(len(holding), len(all_checks)),
        "couverture_citations": _rate(len(grounded), len(factual)),
        "part_soutenue": _rate(len(supported), len(all_checks)),
        "par_degre": by_level,
        "ecarts": [c.mismatch for c in all_checks if c.mismatch][:20],
        "lecture": (
            "La précision porte sur les citations produites, la couverture sur "
            "les assertions qui avancent un fait. « Soutenu » est un recoupement "
            "lexical entre l'assertion et le passage, non une implication."
        ),
    }
