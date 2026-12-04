"""
GOV-AI 2.0 — OCR des scans pour établir leur identité documentaire.

Rend les premières pages d'un PDF en image, les passe à Tesseract, et met le
texte reconnu en cache sur disque.

Registre d'actions : **I04** (mesurer et comparer l'OCR) et **D04** (provenance),
en appui du classement du corpus.

## Pourquoi seulement les premières pages

Classer un acte demande son **préambule** : type, numéro, date, intitulé. Ces
quatre éléments tiennent sur la première page, deux au plus quand un en-tête de
transmission précède. OCRiser les 1 751 pages des scans isolés coûterait
plusieurs heures de CPU sur une machine qui en alloue deux à l'API, pour
produire 99 % de texte dont le classement n'a aucun besoin.

L'OCR intégral reste nécessaire avant **indexation** — c'est un travail distinct,
que `--pages all` permet de lancer quand le reste du banc sera prêt. Les deux
usages partagent le même cache : une page déjà reconnue ne l'est pas deux fois.

## Ce que ce module mesure, et ce qu'il ne mesure pas

Il relève le temps par page, le nombre de caractères produits et la **confiance
moyenne rapportée par Tesseract**. Ce sont des indicateurs d'exploitabilité :
ils signalent les documents à reprendre.

Ils ne sont pas un taux d'erreur. CER et WER exigent une transcription de
référence établie à la main, que personne n'a produite pour ce corpus. L'action
I04 appelle cette campagne sur un petit lot stratifié ; ce module fournit
l'outil et les temps, pas la vérité terrain.
"""
from __future__ import annotations

import hashlib
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:
    import fitz  # type: ignore
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore


#: Résolution de rendu. Tesseract est étalonné pour viser environ 300 ppp sur
#: du texte imprimé ; en deçà de 200 la reconnaissance des chiffres et des
#: signes diacritiques se dégrade nettement, et les numéros d'actes comme les
#: dates en dépendent entièrement.
RENDER_DPI = 300

#: Pages lues pour établir l'identité. Deux suffisent au préambule ; la
#: troisième couvre les actes précédés d'un bordereau de transmission.
IDENTITY_PAGES = 3

#: Langues Tesseract. Beaucoup d'actes camerounais sont bilingues dans un même
#: document : séparer les deux passes doublerait le coût sans gain.
OCR_LANGUAGES = "fra+eng"

#: En deçà de cette confiance moyenne, le texte reconnu est jugé trop incertain
#: pour fonder un classement. Seuil de signalement, non de rejet : la décision
#: reste consignée et révisable.
CONFIDENCE_FLOOR = 60.0


@dataclass
class OcrPageResult:
    page_index: int
    text: str
    duration_ms: float
    mean_confidence: Optional[float]
    from_cache: bool
    error: Optional[str] = None


@dataclass
class OcrResult:
    """Résultat de l'OCR d'un document, avec ses mesures."""
    sha256: str
    pages_requested: int
    pages: list[OcrPageResult] = field(default_factory=list)
    render_error: Optional[str] = None

    @property
    def text(self) -> str:
        return "\n".join(page.text for page in self.pages if page.text)

    @property
    def total_ms(self) -> float:
        return sum(page.duration_ms for page in self.pages)

    @property
    def mean_confidence(self) -> Optional[float]:
        values = [p.mean_confidence for p in self.pages if p.mean_confidence is not None]
        return round(statistics.fmean(values), 1) if values else None

    @property
    def chars(self) -> int:
        return len(self.text.strip())

    @property
    def usable(self) -> bool:
        """
        Texte jugé exploitable pour un classement.

        Deux conditions : assez de caractères pour contenir un préambule, et
        une confiance qui ne disqualifie pas la lecture. Un document illisible
        doit être repris, pas classé au hasard.
        """
        if self.chars < 80:
            return False
        confidence = self.mean_confidence
        return confidence is None or confidence >= CONFIDENCE_FLOOR

    def to_dict(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "pages_requested": self.pages_requested,
            "pages_done": len(self.pages),
            "pages_from_cache": sum(1 for p in self.pages if p.from_cache),
            "chars": self.chars,
            "total_ms": round(self.total_ms, 1),
            "ms_per_page": round(self.total_ms / len(self.pages), 1) if self.pages else None,
            "mean_confidence": self.mean_confidence,
            "usable": self.usable,
            "render_error": self.render_error,
            "page_errors": [
                {"page": p.page_index, "error": p.error} for p in self.pages if p.error
            ],
        }


class OcrCache:
    """
    Cache disque du texte reconnu, indexé par empreinte de page rendue.

    La clé est l'empreinte des octets de l'image, non le chemin du fichier :
    deux copies du même scan, ou le même fichier déplacé par le classement,
    partagent leurs pages reconnues. Sur un corpus où 24 fichiers sont des
    doublons, ce n'est pas un détail.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # Deux niveaux : un répertoire de plusieurs milliers d'entrées est
        # pénible à parcourir sur un système de fichiers Windows.
        return self.root / key[:2] / f"{key}.txt"

    def get(self, key: str) -> Optional[str]:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return None

    def put(self, key: str, text: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.write_text(text, encoding="utf-8")
        except OSError:
            pass


def ocr_document(
    path: Path,
    sha256: str,
    cache: OcrCache,
    pages: int = IDENTITY_PAGES,
    languages: str = OCR_LANGUAGES,
    dpi: int = RENDER_DPI,
) -> OcrResult:
    """
    OCRise les `pages` premières pages d'un PDF (ou toutes si `pages <= 0`).

    Les erreurs sont conservées page par page plutôt que propagées : un scan
    dont la page 2 est corrompue reste classable sur sa page 1, et c'est
    précisément le genre de document que le corpus contient.
    """
    result = OcrResult(sha256=sha256, pages_requested=pages)

    if fitz is None:
        result.render_error = "PyMuPDF indisponible"
        return result

    try:
        document = fitz.open(path)
    except Exception as exc:
        result.render_error = f"{type(exc).__name__}: {exc}"
        return result

    try:
        if document.needs_pass:
            result.render_error = "PDF chiffré"
            return result
        limit = document.page_count if pages <= 0 else min(pages, document.page_count)
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)

        for index in range(limit):
            started = time.perf_counter()
            try:
                pixmap = document.load_page(index).get_pixmap(matrix=matrix, colorspace=fitz.csGRAY)
                image_bytes = pixmap.tobytes("png")
            except Exception as exc:
                result.pages.append(OcrPageResult(
                    page_index=index, text="", duration_ms=(time.perf_counter() - started) * 1000,
                    mean_confidence=None, from_cache=False,
                    error=f"rendu impossible : {type(exc).__name__}: {exc}",
                ))
                continue

            key = hashlib.sha256(image_bytes + languages.encode()).hexdigest()[:24]
            cached = cache.get(key)
            if cached is not None:
                result.pages.append(OcrPageResult(
                    page_index=index, text=cached,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    mean_confidence=None, from_cache=True,
                ))
                continue

            text, confidence, error = _run_tesseract(image_bytes, languages)
            if error is None:
                cache.put(key, text)
            result.pages.append(OcrPageResult(
                page_index=index, text=text,
                duration_ms=(time.perf_counter() - started) * 1000,
                mean_confidence=confidence, from_cache=False, error=error,
            ))
    finally:
        document.close()

    return result


def _run_tesseract(image_bytes: bytes, languages: str) -> tuple[str, Optional[float], Optional[str]]:
    """
    Reconnaissance d'une page, avec sa confiance moyenne.

    `image_to_data` est préféré à `image_to_string` : il livre le texte **et**
    la confiance par mot pour le même coût de reconnaissance. Sans la
    confiance, rien ne distingue une page bien reconnue d'une page de bruit —
    et une identité tirée de bruit se classe quand même, silencieusement.
    """
    try:
        import pytesseract
        from PIL import Image, ImageFilter
    except ImportError as exc:
        return "", None, f"dépendance absente : {exc}"

    from io import BytesIO

    try:
        image = Image.open(BytesIO(image_bytes))
        # Même pré-traitement que `app/services/ingestion/ocr_processor.py`,
        # pour que les mesures d'ici décrivent la chaîne appliquée en
        # ingestion et non une autre.
        image = image.convert("L").filter(ImageFilter.SHARPEN)

        data = pytesseract.image_to_data(
            image, lang=languages, config="--oem 3 --psm 3",
            output_type=pytesseract.Output.DICT,
        )
    except Exception as exc:
        return "", None, f"{type(exc).__name__}: {exc}"

    words = data.get("text") or []
    confidences = data.get("conf") or []
    kept: list[str] = []
    scores: list[float] = []
    for word, raw_confidence in zip(words, confidences):
        if not str(word).strip():
            continue
        kept.append(str(word))
        try:
            value = float(raw_confidence)
        except (TypeError, ValueError):
            continue
        # Tesseract rend -1 pour les blocs sans estimation : les compter
        # écraserait la moyenne.
        if value >= 0:
            scores.append(value)

    text = " ".join(kept)
    confidence = round(statistics.fmean(scores), 1) if scores else None
    return text, confidence, None


def probe_from_ocr(result: OcrResult, page_count: int, chars_per_page_median: float):
    """
    Construit un `PdfProbe` portant le texte reconnu.

    Permet de faire passer un scan par exactement le même chemin
    d'identification qu'un PDF texte, en conservant la trace de l'origine OCR
    (`head_from_ocr`). Les mesures de texte extractible restent celles du
    fichier d'origine : ce que l'OCR produit ne le rend pas indexable sans
    réécriture, et confondre les deux ferait disparaître le travail restant.
    """
    from scripts.corpus.corpus_identity import HEAD_CHARS, PdfProbe

    return PdfProbe(
        page_count=page_count,
        pages_sampled=len(result.pages),
        chars_per_page_median=chars_per_page_median,
        chars_per_page_max=0,
        text_pages_ratio=0.0,
        head_text=result.text[:HEAD_CHARS],
        head_from_ocr=True,
    )
