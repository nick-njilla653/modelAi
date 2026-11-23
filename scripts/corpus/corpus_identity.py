"""
GOV-AI 2.0 — Identité documentaire : lecture d'un PDF et extraction de ce qui
permet de le nommer, le dater, le classer et le dédupliquer.

Ce module ne décide rien et n'écrit rien. Il répond à une seule question :
« qu'est-ce que ce fichier, d'après son contenu et son nom ? ». Les décisions
de classement et de déplacement appartiennent à `inventory_corpus.py` et
`organize_corpus.py`.

Registre d'actions : D04 (versionner les textes et la provenance), I03
(vérifier les deux périmètres), I04 (mesurer et comparer l'OCR), F01
(reproductibilité et identité des données).

Choix assumés :
  - Le nom de fichier est un indice, jamais une preuve. Le texte de la première
    page prime quand les deux se contredisent, et le désaccord est conservé
    dans `conflits` au lieu d'être arbitré en silence.
  - « scan » n'est pas une propriété binaire du fichier mais une mesure : le
    nombre de caractères extractibles par page. Le seuil est explicite et
    reproductible, et la valeur mesurée est conservée pour pouvoir le changer
    sans tout relire.
  - Aucune date n'est inventée. Un acte sans date lisible reste sans date.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

try:  # PyMuPDF
    import fitz  # type: ignore
except ImportError:  # pragma: no cover - dépendance déclarée dans requirements.txt
    fitz = None  # type: ignore


#: Au-dessous de ce nombre de caractères extractibles par page, la page est
#: tenue pour non textuelle (image). Seuil volontairement bas : une page de
#: garde légitime est presque vide, d'où la décision prise sur la médiane des
#: pages échantillonnées et non sur la première.
SCAN_CHARS_PER_PAGE = 120

#: Nombre de pages lues pour mesurer le texte extractible. Lire 2,7 Gio de PDF
#: intégralement coûte des heures ; un échantillon début/milieu/fin suffit à
#: distinguer un PDF texte d'un scan.
SAMPLE_PAGES = 6

#: Caractères de tête servant à l'identification (titre, numéro, date).
HEAD_CHARS = 3000


# ── Types d'actes, par ordre de spécificité décroissante ──────────────────────
# L'ordre compte : « loi organique » doit être testé avant « loi », « décret »
# avant « arrêté » lorsque les deux mots coexistent (un arrêté pris en
# application d'un décret cite le décret dès son intitulé).

_TYPE_RULES: list[tuple[str, re.Pattern[str]]] = [
    # « Constitution » doit désigner l'objet de l'acte, non un visa qui a fui.
    #
    # Le motif large `\bconstitutions?\b` plaçait dans `01_constitution` tout
    # décret dont le préambule mal découpé laissait passer « Vu la
    # Constitution ; » — trois des quatre fichiers du dossier. La conséquence
    # dépasse le rangement : `RerankingService._compute_metadata_weight`
    # pondère le type « constitution » à 1,0, et ces décrets surclassaient
    # de vraies lois dans les résultats de recherche.
    ("constitution", re.compile(
        r"portant\s+r[eé]vision\s+de\s+la\s+constitution|"
        r"\bconstitution\s+de\s+la\s+r[eé]publique\b|"
        r"\bto\s+amend\s+the\s+constitution\b|"
        r"^\W{0,40}constitutions?\b", re.I)),
    ("acte_ohada", re.compile(r"\bohada\b|\bacte\s+uniforme\b|\buniform\s+act\b", re.I)),
    ("loi_organique", re.compile(r"\blois?\s+organique\b|\borganic\s+law\b", re.I)),
    ("ordonnance", re.compile(r"\bordonnances?\b|\bordinances?\b", re.I)),
    ("loi", re.compile(r"\blois?\s*(?:n|no|n°|number)?\b|\blaws?\s*(?:n|no|n°)?\b|\bcode\b", re.I)),
    ("decret", re.compile(r"\bd[eé]crets?\b|\bdecrees?\b", re.I)),
    ("arrete", re.compile(r"\barr[eê]t[eé]s?\b|\border\b", re.I)),
    # CIREX : circulaire d'exécution budgétaire du MINFI, acronyme courant dans
    # la documentation camerounaise et seul indice de type sur plusieurs de ces
    # documents.
    ("circulaire", re.compile(
        r"\bcirculaires?\b|\binstructions?\b|\bcircular\b|\bCIREX\b", re.I)),
    ("convention_internationale", re.compile(
        r"\bconventions?\b|\baccords?\b|\bchartes?\b|\bprotocoles?\b|"
        r"\btreaty\b|\bagreement\b|\bcharter\b", re.I)),
    ("jurisprudence", re.compile(r"\bjurisprudence\b|\barr[eê]t\s+n\b|\bjugement\b|\bruling\b", re.I)),
    ("guide_procedure", re.compile(r"\bguides?\b|\bmanuels?\b|\bmanual\b|\bhandbook\b|\bnotice\b", re.I)),
    ("formulaire", re.compile(r"\bformulaires?\b|\bform\b|\bcahier\s+de\s+charges?\b", re.I)),
    ("note_de_service", re.compile(r"\bnotes?\s+de\s+service\b|\bcommuniqu[eé]\b", re.I)),
]

#: Fin du préambule d'un acte camerounais.
#:
#: La structure est invariable : en-tête (ministère, « République du Cameroun »),
#: puis la désignation de l'acte lui-même — « ARRÊTÉ N° … DU … portant … » —,
#: puis l'autorité signataire et la longue liste des « Vu » citant d'autres
#: textes. Tout ce qui suit le premier « Vu » parle d'actes tiers.
#:
#: C'est le point décisif de ce module : chercher le numéro ou la date dans la
#: tête entière revient à attribuer à l'arrêté le numéro de la première loi
#: qu'il cite. Un arrêté du MINADER a ainsi été étiqueté « loi 93/015 du
#: 22 décembre 1993 » avant cette correction.
_PREAMBLE_END = re.compile(
    r"(?:^|\n|\s)(?:"
    r"vu\s+(?:l[ae]\s|les\s|l.|le\s)|"
    r"having\s+regard\s+to|"
    r"le\s+pr[eé]sident\s+de\s+la\s+r[eé]publique|"
    r"the\s+president\s+of\s+the\s+republic|"
    r"le\s+premier\s+ministre|the\s+prime\s+minister|"
    r"le\s+ministre\b|the\s+minister\b|"
    r"d[eé]cr[eè]te\s*[:;]|arr[eê]te\s*[:;]|ordonne\s*[:;]|"
    r"hereby\s+(?:decrees?|orders?)|"
    r"titre\s+(?:i|premier|1)\b|chapitre\s+(?:i|premier|1)\b|"
    r"article\s+(?:1er|1|premier)\b|section\s+1\b|"
    r"la\s+constitution\s*[;,]|the\s+constitution\s*[;,]"
    r")",
    re.I,
)

#: Dans plusieurs scans, la colonne des « Vu » forme un bloc de texte distinct
#: que PyMuPDF restitue après les textes cités : la page commence alors
#: directement par « la Constitution ; la loi n° 2000/11 du … ». Rien ne signale
#: plus la frontière, et le premier texte cité serait pris pour l'acte lui-même.
#: Ces deux contrôles reconnaissent une liste de visas pour ce qu'elle est.
_VISA_LIST_START = re.compile(
    r"^\W*(?:l[ae]\s+(?:constitution|lois?|d[eé]crets?|ordonnances?|arr[eê]t[eé]s?|chartes?)\b|"
    r"l.(?:ordonnance|arr[eê]t[eé]|acte)\b|les\s+lois\b|"
    r"the\s+constitution\b|laws?\s+n)",
    re.I,
)
_CITED_ACT = re.compile(
    r"\bn\s*[°ºoO0\"']{0,2}\s*(?:19|20)\d{2}\s*[/\-]\s*\d", re.I
)

#: Un acte pris « pour l'application de » ou « modifiant » un autre cite ce
#: dernier dès son intitulé. Ces amorces sont retirées avant la détection de
#: type, sinon tout arrêté d'application d'un décret est classé « décret ».
_REFERENCE_NOISE = re.compile(
    r"\b(?:pour\s+l.application|en\s+application\s+d|modifiant|compl[eé]tant|"
    r"abrogeant|pris\s+en\s+application|"
    r"amending|repealing|in\s+application\s+of)\b.{0,200}",
    re.I | re.S,
)


# ── Domaines métier ───────────────────────────────────────────────────────────
# Le dossier source `justice/` mélange décentralisation, finances locales,
# état civil, numérique et PME. Ces règles reclassent sur le fond ; `autre`
# reste un domaine légitime plutôt qu'un fourre-tout masqué.

_DOMAIN_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("decentralisation", re.compile(
        r"\bd[eé]centralisation\b|\bcollectivit[eé]s?\s+territoriales?\b|\bCTD\b|"
        r"\bcommunes?\b|\bmunicipal\b|\br[eé]gions?\b|\bconseillers?\s+(?:r[eé]gionaux|municipaux)\b|"
        r"\bMINDDEVEL\b|\bcomp[eé]tences?\s+transf[eé]r[eé]es?\b|\blocal\s+author", re.I)),
    ("finances_publiques", re.compile(
        r"\bfiscalit[eé]\b|\btaxation\b|\bimp[oô]ts?\b|\bcomptabilit[eé]\s+publique\b|"
        r"\br[eé]gime\s+financier\b|\bbudget\b|\btr[eé]sor\b|\bMINFI\b|\bdotation\b|"
        r"\bnomenclature\s+budg[eé]taire\b|\bfinances?\s+locales?\b|"
        r"\bsituation\s+[eé]conomique\b|\bcaisse\s+des\s+d[eé]p[oô]ts\b|"
        r"\bmarch[eé]s\s+publics\b|\bpublic\s+contracts\b|\bfinancial\s+year\b", re.I)),
    ("etat_civil", re.compile(
        r"\b[eé]tat\s+civil\b|\bcivil\s+registration\b|\bfaits?\s+d.[eé]tat\s+civil\b|"
        r"\bacte\s+de\s+naissance\b|\bbirth\s+certificate\b|\bBUNEC\b", re.I)),
    ("numerique_telecoms", re.compile(
        r"\bcybers[eé]curit[eé]\b|\bcybercriminalit[eé]\b|\bcommunications?\s+[eé]lectroniques?\b|"
        r"\bt[eé]l[eé]communications?\b|\bANTIC\b|\bMINPOSTEL\b|\bnum[eé]rique\b|"
        r"\bdonn[eé]es\s+personnelles\b|\be-?gouvernement\b|"
        r"\bsites?\s+internet\b|\bsites?\s+web\b|\binternet\b|\bdigital\b", re.I)),
    # Ratifications d'accords, de traités et d'emprunts extérieurs : plus d'un
    # tiers des actes de la Présidence. Sans ce domaine, ils tombaient tous
    # dans « autre », qui devenait le premier domaine du corpus et ne disait
    # rien.
    ("relations_internationales", re.compile(
        r"\bratifi(?:er|cation|e)\w*\b|\bto\s+ratify\b|\btrait[eé]s?\b|\btreaty\b|"
        r"\baccords?\s+de\s+(?:pr[eê]t|financement|si[eè]ge)\b|\bloan\s+agreement\b|"
        r"\bconventions?\s+internationales?\b|\bprotocoles?\s+(?:additionnels?|facultatifs?)\b|"
        r"\bvisas?\b|\bambassades?\b|\bcoop[eé]ration\s+internationale\b|"
        r"\bNations\s+Unies\b|\bUnited\s+Nations\b|\bUnion\s+africaine\b|\bAfrican\s+Union\b|"
        r"\bOrganisation\s+(?:mondiale|internationale)\b", re.I)),
    ("transport_aviation", re.compile(
        r"\ba[eé]rodromes?\b|\ba[eé]roports?\b|\ba[eé]ronautiques?\b|\baviation\s+civile\b|"
        r"\bcivil\s+aviation\b|\bchemins?\s+de\s+fer\b|\bferroviaires?\b|"
        r"\bports?\s+(?:autonomes?|maritimes?)\b|\bmaritimes?\b|\bnavigation\b", re.I)),
    ("pme_investissement", re.compile(
        r"\bPME\b|\bpetites?\s+et\s+moyennes?\s+entreprises?\b|\bMINPMEESA\b|\bincubation\b|"
        r"\bartisanat\b|\binvestissement\s+priv[eé]\b|\bpartenariat\s+public\b|"
        r"\bzones?\s+[eé]conomiques?\b|\bdroit\s+commercial\b|\bsmall\s+and\s+medium", re.I)),
    ("fonction_publique", re.compile(
        r"\bfonction\s+publique\b|\bfonctionnaires?\b|\bstatut\s+(?:sp[eé]cial|g[eé]n[eé]ral)\b|"
        r"\bagents?\s+de\s+l.[EÉ]tat\b|\btraitement\s+salarial\b|\bemplois?\s+communaux\b|"
        r"\bs[uû]ret[eé]\s+nationale\b|\bhonorariat\b", re.I)),
    ("justice_penal", re.compile(
        r"\bcode\s+p[eé]nal\b|\bproc[eé]dure\s+p[eé]nale\b|\bpeine\b|\bd[eé]tention\b|"
        r"\bgarde\s+[aà]\s+vue\b|\btribunal\b|\bcour\s+d.appel\b|\bd[eé]ontologie\b|"
        r"\bcriminal\s+procedure\b|\bpenal\s+code\b", re.I)),
    ("amenagement_environnement", re.compile(
        r"\burbanisme\b|\bam[eé]nagement\b|\bfoncier\b|\bcadastre\b|\benvironnement\b|"
        r"\bfor[eê]ts?\b|\breboisement\b|\bassainissement\b|\beau\s+potable\b|"
        r"\bvoiries?\b|\broutes?\b|\btransports?\b", re.I)),
    ("sante_social_education", re.compile(
        r"\bsant[eé]\b|\bh[oô]pital\b|\bMINSANTE\b|\b[eé]ducation\b|\bMINEDUB\b|\bMINESEC\b|"
        r"\benseignement\b|\balphab[eé]tisation\b|\bformation\s+professionnelle\b|"
        r"\baction\s+sociale\b|\bpersonnes?\s+handicap[eé]es?\b|\bindigents?\b|"
        r"\bjeunesse\b|\bsports?\b|\bculture\b|\btourisme\b", re.I)),
    ("electoral_institutionnel", re.compile(
        r"\bcode\s+[eé]lectoral\b|\b[eé]lections?\b|\bcoll[eè]ges?\s+[eé]lectoraux\b|"
        r"\bAssembl[eé]e\s+nationale\b|\bS[eé]nat\b|\bPr[eé]sidence\s+de\s+la\s+R[eé]publique\b|"
        r"\borganisation\s+du\s+minist[eè]re\b|\borganigramme\b|"
        r"\bconseil\s+[eé]conomique\s+et\s+social\b|\bcomit[eé]s?\s+interminist[eé]riels?\b|"
        r"\bcomit[eé]s?\s+de\s+pilotage\b|\bordres?\s+nationa\w+\b|"
        r"\bconseil\s+sup[eé]rieur\s+de\s+la\s+magistrature\b|\bHigher\s+Judicial\s+Council\b", re.I)),
]


# ── Institutions émettrices ───────────────────────────────────────────────────

_INSTITUTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("presidence", re.compile(r"\bpr[eé]sident\s+de\s+la\s+r[eé]publique\b|\bpr[eé]sidence\b|\bPRC\b|\bpresident\s+of\s+the\s+republic\b", re.I)),
    ("primature", re.compile(r"\bpremier\s+ministre\b|\bprimature\b|\bprime\s+minister\b|\bchef\s+du\s+gouvernement\b", re.I)),
    ("assemblee_nationale", re.compile(r"\bassembl[eé]e\s+nationale\b|\bnational\s+assembly\b", re.I)),
    ("senat", re.compile(r"\bs[eé]nat\b|\bsenate\b", re.I)),
    ("ohada", re.compile(r"\bohada\b", re.I)),
    ("ministere", re.compile(r"\bminist[eè]re\b|\bministre\b|\bministry\b|\bminister\b|\bMIN[A-Z]{3,}\b")),
    ("commune", re.compile(r"\bmaire\b|\bmairie\b|\bconseil\s+municipal\b", re.I)),
]

#: Sigles ministériels rencontrés dans le corpus. Sert à nommer l'émetteur plus
#: précisément que « ministere ».
_MINISTRY_ACRONYM = re.compile(
    r"\bMIN(?:DDEVEL|FI|AT|ADER|AS|CULT|EFOP|SANTE|ESEC|EDUB|JEC|TOUR|FOF|"
    r"PMEESA|POSTEL|DCAF|HDU|TP|EE|EPIA|REX|DEF|SUP|COM|TRANSPORT)\b"
)


# ── Numéros et dates ──────────────────────────────────────────────────────────

#: Numéro d'acte. Le corpus étant largement issu de scans OCRisés, le signe « ° »
#: ressort en « 0 », « o » ou « " » : « n02004/017 » et « n"2004/018 » désignent
#: tous deux le n° 2004/017. Le motif tolère ces variantes plutôt que de
#: manquer un numéro sur deux.
#: La classe du « ° » admet les guillemets et apostrophes — l'OCR rend souvent
#: « n° » en « n" » ou « n' » — mais **jamais** les chiffres ni les lettres
#: o/O : ceux-là se confondent avec le numéro lui-même, et « N 000062 » y
#: perdrait ses zéros significatifs. Le cas du zéro est traité après coup par
#: `_OCR_DEGREE_PREFIX`.
#: Formes rencontrées, toutes attestées dans le corpus :
#:   « N° 2013/287 »   « No. 2024/100 »   « n02004/017 »   « n"2004/018 »
#:   « N_2020_773 »    « N 2023_08500_PM »
#: La lettre « o » est admise (« No. »), le point et le tiret bas comme
#: séparateurs — mais jamais un chiffre, qui se confondrait avec le numéro et
#: amputerait « N 000062 » de ses zéros significatifs.
_ACT_NUMBER = re.compile(
    r"\bn[°ºo⁰\"'”’]{0,2}\.?\s*[:\-_]?\s*"
    r"((?:19|20)?\d{2,6}(?:[/\-_\s]*[0-9A-Za-z][0-9A-Za-z/\-_\.]{0,30})?)",
    re.I,
)

#: Signe « ° » rendu en « 0 » par l'OCR, collé au numéro : « n02004/017 »
#: désigne le n° 2004/017.
#:
#: Ce zéro ne peut pas être absorbé par la classe du « ° » dans le motif
#: principal : elle mangerait aussi les zéros significatifs de « N 000062 »,
#: et le numéro ressortirait amputé. Le départage se fait donc après coup, sur
#: un critère vérifiable — un zéro suivi d'un millésime et d'un séparateur est
#: un « ° » mal lu, car aucun numéro d'acte camerounais ne commence par un zéro
#: suivi d'une année.
_OCR_DEGREE_PREFIX = re.compile(r"^0((?:19|20)\d{2}[/\-].+)$")

#: Fin du numéro : les noms de fichiers du corpus enchaînent numéro et objet
#: sans séparateur (« 000062AMINDDEVEL-DU-18-AVR-2022-fixant-la-nomenclature »).
#: Ces mots marquent le passage du numéro à la date ou à l'intitulé.
_NUMBER_TAIL = re.compile(
    r"(?i)[\s\-/]*\b(?:du|of|dated|portant|fixant|modifiant|compl[eé]tant|"
    r"pr[eé]cisant|relatif|relative|rendant|instituant|organisant|cr[eé]ant)\b"
)

_MONTHS = {
    "janvier": 1, "january": 1, "fevrier": 2, "february": 2, "mars": 3, "march": 3,
    "avril": 4, "april": 4, "mai": 5, "may": 5, "juin": 6, "june": 6,
    "juillet": 7, "july": 7, "aout": 8, "august": 8, "septembre": 9, "september": 9,
    "octobre": 10, "october": 10, "novembre": 11, "november": 11,
    "decembre": 12, "december": 12,
}
_DATE_TEXT = re.compile(
    r"\b(\d{1,2})\s*(?:er)?\s+(" + "|".join(_MONTHS) + r")\s+((?:19|20)\d{2})\b", re.I
)
_DATE_NUM = re.compile(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-]((?:19|20)\d{2})\b")
_DATE_COMPACT = re.compile(r"\b(\d{2})(\d{2})((?:19|20)\d{2})\b")

#: Marqueurs de langue : la détection statistique (langdetect) confond un texte
#: juridique FR et EN truffé de latinismes. Des marqueurs explicites tranchent
#: mieux sur les têtes de documents normalisés.
_FR_MARKERS = re.compile(r"\b(?:r[eé]publique\s+du\s+cameroun|le\s+pr[eé]sident|portant|vu\s+la|arr[eê]te|d[eé]cr[eè]te|article\s+\d)\b", re.I)
_EN_MARKERS = re.compile(r"\b(?:republic\s+of\s+cameroon|the\s+president|hereby|whereas|having\s+regard|section\s+\d|to\s+lay\s+down)\b", re.I)


def _strip_accents(value: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", value) if not unicodedata.combining(c)
    )


def slugify(value: str, max_length: int = 110) -> str:
    """Nom de fichier portable : ASCII, minuscules, tirets."""
    text = _strip_accents(value).lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    text = re.sub(r"-{2,}", "-", text)
    return text[:max_length].strip("-") or "sans-titre"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class PdfProbe:
    """Ce que la lecture du PDF établit, sans interprétation."""
    page_count: int = 0
    pages_sampled: int = 0
    chars_per_page_median: float = 0.0
    chars_per_page_max: int = 0
    text_pages_ratio: float = 0.0
    head_text: str = ""
    encrypted: bool = False
    read_error: Optional[str] = None
    #: Vrai lorsque `head_text` provient de l'OCR et non de la couche texte du
    #: PDF. La distinction est conservée jusque dans le manifeste : une
    #: identité établie sur de l'OCR porte le taux d'erreur de l'OCR, et ne
    #: vaut pas celle lue dans un PDF texte.
    head_from_ocr: bool = False

    @property
    def is_readable(self) -> bool:
        return self.read_error is None and self.page_count > 0

    @property
    def needs_ocr(self) -> bool:
        """Scan présumé : trop peu de texte extractible pour indexer le fichier."""
        return self.is_readable and self.chars_per_page_median < SCAN_CHARS_PER_PAGE


def probe_pdf(path: Path, sample_pages: int = SAMPLE_PAGES) -> PdfProbe:
    """
    Mesure le texte extractible d'un PDF sur un échantillon de pages.

    L'échantillon couvre le début, le milieu et la fin : un acte scanné peut
    porter une première page texte (page de garde générée) et des pages image
    ensuite, et la médiane sur un échantillon étalé le révèle là où la
    première page mentirait.
    """
    if fitz is None:
        return PdfProbe(read_error="PyMuPDF indisponible")

    try:
        with fitz.open(path) as doc:
            probe = PdfProbe(page_count=doc.page_count, encrypted=bool(doc.needs_pass))
            if doc.needs_pass:
                probe.read_error = "PDF chiffré"
                return probe
            if doc.page_count == 0:
                probe.read_error = "PDF sans page"
                return probe

            indices = _sample_indices(doc.page_count, sample_pages)
            lengths: list[int] = []
            head_parts: list[str] = []
            for position, index in enumerate(indices):
                text = doc.load_page(index).get_text("text") or ""
                lengths.append(len(text.strip()))
                if position < 2:
                    head_parts.append(text)

            probe.pages_sampled = len(lengths)
            probe.chars_per_page_median = _median(lengths)
            probe.chars_per_page_max = max(lengths) if lengths else 0
            probe.text_pages_ratio = (
                sum(1 for n in lengths if n >= SCAN_CHARS_PER_PAGE) / len(lengths)
                if lengths else 0.0
            )
            probe.head_text = re.sub(r"[ \t]+", " ", "\n".join(head_parts))[:HEAD_CHARS]
            return probe
    except Exception as exc:  # fichier tronqué, non-PDF déguisé, droits…
        return PdfProbe(read_error=f"{type(exc).__name__}: {exc}")


def _sample_indices(page_count: int, sample: int) -> list[int]:
    if page_count <= sample:
        return list(range(page_count))
    step = page_count / sample
    return sorted({min(page_count - 1, int(i * step)) for i in range(sample)})


def _median(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2


@dataclass
class DocumentIdentity:
    """Identité proposée pour un fichier source."""
    origin_path: str
    filename: str
    size_bytes: int
    sha256: str
    page_count: int
    chars_per_page_median: float
    text_pages_ratio: float
    needs_ocr: bool
    readable: bool
    read_error: Optional[str]
    doc_type: str
    #: « texte » (couche texte du PDF), « ocr » (texte reconnu),
    #: « nom_fichier » ou « defaut ». Conditionne la confiance à accorder au
    #: classement.
    doc_type_source: str
    identity_from_ocr: bool
    domain: str
    institution: Optional[str]
    ministry_acronym: Optional[str]
    act_number: Optional[str]
    #: Numéro réduit à ses caractères significatifs, pour comparer deux
    #: graphies du même acte : « 0011/A/MINDDEVEL » lu dans le texte et
    #: « 00011AMINDDEVEL » lu dans un nom de fichier désignent le même arrêté.
    act_number_key: Optional[str]
    act_date: Optional[str]
    language: str
    bilingual: bool
    title: str
    slug: str
    conflicts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def identify(
    path: Path,
    root: Path,
    probe: Optional[PdfProbe] = None,
    original_filename: Optional[str] = None,
) -> DocumentIdentity:
    """
    Construit l'identité d'un fichier à partir de son contenu puis de son nom.

    Le nom de fichier sert de recours quand le PDF est un scan : sans texte
    extractible, il reste le seul indice disponible, et c'est consigné dans
    `doc_type_source` pour que l'on sache sur quoi repose le classement.
    """
    probe = probe or probe_pdf(path)
    # Le nom d'origine, quand le registre le connaît, remplace le nom courant :
    # celui-ci peut être le slug d'un classement antérieur, plus pauvre que
    # l'original (voir `scripts/corpus/identity_ledger.py`).
    name_hint = _name_as_text(path, original_filename)
    head = probe.head_text or ""
    preamble = _preamble(head)
    conflicts: list[str] = []
    notes: list[str] = []

    type_from_text = _detect_type(preamble) if preamble.strip() else None
    type_from_name = _detect_type(name_hint)
    if type_from_text and type_from_name and type_from_text != type_from_name:
        conflicts.append(f"type: texte={type_from_text} nom={type_from_name}")
    doc_type = type_from_text or type_from_name or "autre"
    if type_from_text:
        doc_type_source = "ocr" if probe.head_from_ocr else "texte"
    else:
        doc_type_source = "nom_fichier" if type_from_name else "defaut"

    # Domaine et institution se lisent sur toute la tête : les « Vu » sont ici
    # un signal utile, un arrêté qui cite dix textes de décentralisation
    # appartient bien à ce domaine.
    combined = f"{head}\n{name_hint}"
    domain = _detect_domain(combined)
    institution = _detect_institution(preamble or combined)
    acronym_match = _MINISTRY_ACRONYM.search(combined.upper())
    acronym = acronym_match.group(0) if acronym_match else None

    # Numéro et date : préambule uniquement, jamais la tête entière.
    #
    # Ordre des sources inversé lorsque le préambule vient de l'OCR. Les noms
    # de fichiers des portails officiels sont transcrits à la main — « Decree
    # No. 2022/170 of 23 May 2022 to ratify… » — tandis que le numéro imprimé
    # sur un acte scanné ressort en « 2 0 2 2 I 1 7 0 », et la date en tampon
    # illisible. Sur ces documents, le nom est la meilleure preuve disponible,
    # et l'OCR fournissait parfois la date d'un texte cité à la place.
    #
    # Le désaccord entre les deux sources n'est jamais tranché en silence : il
    # est consigné dans `conflicts`.
    number_from_text = _extract_act_number(preamble)
    number_from_name = _extract_act_number(name_hint)
    date_from_text = _extract_date(preamble)
    date_from_name = _extract_date(name_hint)

    if probe.head_from_ocr:
        act_number = number_from_name or number_from_text
        act_date = date_from_name or date_from_text
    else:
        act_number = number_from_text or number_from_name
        act_date = date_from_text or date_from_name

    if number_from_text and number_from_name:
        if normalize_act_number(number_from_text) != normalize_act_number(number_from_name):
            conflicts.append(
                f"numéro : texte={number_from_text} nom={number_from_name} "
                f"(retenu : {act_number})"
            )
    if date_from_text and date_from_name and date_from_text != date_from_name:
        conflicts.append(
            f"date : texte={date_from_text} nom={date_from_name} (retenue : {act_date})"
        )
    language, bilingual = _detect_language(head, name_hint)

    if not preamble.strip() and probe.is_readable and head.strip():
        notes.append("préambule non isolé : le texte commence par les visas ou les articles")

    if probe.needs_ocr:
        notes.append(
            f"scan présumé : {probe.chars_per_page_median:.0f} caractères/page "
            f"(seuil {SCAN_CHARS_PER_PAGE})"
        )
    if not probe.is_readable:
        notes.append(f"illisible : {probe.read_error}")
    if not head.strip() and probe.is_readable:
        notes.append("aucun texte en tête : classement fondé sur le nom de fichier")

    title = _extract_title(preamble) or _extract_title(head) or _humanize(path.stem)
    slug = _build_slug(doc_type, act_number, act_date, title, language)

    return DocumentIdentity(
        origin_path=str(path.relative_to(root)).replace("\\", "/"),
        filename=path.name,
        size_bytes=path.stat().st_size,
        sha256=sha256_file(path),
        page_count=probe.page_count,
        chars_per_page_median=round(probe.chars_per_page_median, 1),
        text_pages_ratio=round(probe.text_pages_ratio, 3),
        needs_ocr=probe.needs_ocr,
        readable=probe.is_readable,
        read_error=probe.read_error,
        doc_type=doc_type,
        doc_type_source=doc_type_source,
        identity_from_ocr=probe.head_from_ocr,
        domain=domain,
        institution=institution,
        ministry_acronym=acronym,
        act_number=act_number,
        act_number_key=normalize_act_number(act_number),
        act_date=act_date,
        language=language,
        bilingual=bilingual,
        title=title,
        slug=slug,
        conflicts=conflicts,
        notes=notes,
    )


def _name_as_text(path: Path, original_filename: Optional[str] = None) -> str:
    """Nom de fichier rendu lisible : séparateurs en espaces, suffixes de copie ôtés."""
    stem = Path(original_filename).stem if original_filename else path.stem
    stem = re.sub(r"\s*\(\d+\)$", "", stem)
    # « ARRETEN°000011AMINDDEVEL » : le type et le numéro sont collés. Sans cette
    # séparation, aucun motif de type ne s'applique et le fichier tombe dans
    # « autre » alors que son nom dit exactement ce qu'il est.
    stem = re.sub(r"(?i)(?<=[a-z])(n\s*[°º]|n(?=[0o]\d))", r" \1", stem)
    stem = re.sub(r"[_\-]+", " ", stem)
    stem = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem)
    parents = " ".join(p.name for p in list(path.parents)[:2])
    return f"{stem} {parents}"


def _preamble(head: str) -> str:
    """
    Partie de la tête de texte qui parle de l'acte lui-même.

    S'arrête au premier visa (« Vu la … »), à l'autorité signataire ou au
    premier article — tout ce qui suit désigne d'autres textes. Renvoie une
    chaîne vide si la coupure tombe trop tôt pour contenir une désignation :
    mieux vaut l'absence d'information qu'une information empruntée.
    """
    flat = re.sub(r"[ \t]+", " ", head)
    match = _PREAMBLE_END.search(flat)
    candidate = flat[: match.start()] if match else flat[:900]
    stripped = candidate.strip()

    if len(stripped) < 25:
        return ""
    if _VISA_LIST_START.match(stripped) or len(_CITED_ACT.findall(stripped)) >= 2:
        return ""
    return candidate


#: Types testés avant tout, quelle que soit leur position.
#:
#: « Loi n° 96/06 portant révision de la Constitution » est formellement une
#: loi, mais c'est la Constitution que l'on cherche : le classement suit
#: l'usage documentaire, non la forme de l'acte. Idem pour les actes uniformes
#: OHADA, dont l'intitulé mentionne souvent le traité qui les porte.
_TYPE_PRIORITY = ("constitution", "acte_ohada")


def _detect_type(text: str) -> Optional[str]:
    """
    Type de l'acte, d'après le **premier** mot de type du préambule.

    Un acte se nomme lui-même avant de citer les autres : « CIRCULAIRE N° …
    relative à l'exécution de la loi de finances » commence par son propre
    type, puis cite une loi. Retenir la règle la plus spécifique faisait
    l'inverse — « loi » l'emportait sur « circulaire », et les circulaires
    d'exécution budgétaire étaient classées parmi les lois.

    La position l'emporte donc sur la spécificité, et les égalités sont
    tranchées par l'ordre de `_TYPE_RULES` (du plus spécifique au plus
    général), ce qui garde « loi organique » devant « loi ».
    """
    cleaned = _REFERENCE_NOISE.sub(" ", text[:1200])

    for doc_type, pattern in _TYPE_RULES:
        if doc_type in _TYPE_PRIORITY and pattern.search(cleaned):
            return doc_type

    best: Optional[str] = None
    best_position = len(cleaned) + 1
    for rank, (doc_type, pattern) in enumerate(_TYPE_RULES):
        if doc_type in _TYPE_PRIORITY:
            continue
        match = pattern.search(cleaned)
        if match is None:
            continue
        if match.start() < best_position:
            best, best_position = doc_type, match.start()
    return best


def _detect_domain(text: str) -> str:
    best: Optional[str] = None
    best_hits = 0
    for domain, pattern in _DOMAIN_RULES:
        hits = len(pattern.findall(text))
        if hits > best_hits:
            best, best_hits = domain, hits
    return best or "autre"


def _detect_institution(text: str) -> Optional[str]:
    for institution, pattern in _INSTITUTION_RULES:
        if pattern.search(text):
            return institution
    return None


def _extract_act_number(text: str) -> Optional[str]:
    match = _ACT_NUMBER.search(text)
    if not match:
        return None
    raw = _NUMBER_TAIL.split(match.group(1))[0]
    raw = re.sub(r"\s+", "", raw).replace("_", "/").strip("/-.")
    degraded = _OCR_DEGREE_PREFIX.match(raw)
    if degraded:
        raw = degraded.group(1)
    # Un numéro réduit à une année isolée n'identifie rien : « n° 2011 » sans
    # séquence est le reste d'un tampon ou d'un OCR tronqué.
    if re.fullmatch(r"(?:19|20)?\d{0,4}", raw) and len(raw) <= 4 and raw.startswith(("19", "20")):
        return None
    return raw.upper() or None


def normalize_act_number(act_number: Optional[str]) -> Optional[str]:
    """
    Réduit un numéro d'acte à sa forme comparable.

    Séparateurs retirés et zéros de tête ôtés : « 0011/A/MINDDEVEL »,
    « 00011AMINDDEVEL » et « 11-A-MINDDEVEL » donnent la même clé. C'est ce qui
    permet de reconnaître deux copies du même arrêté quand l'une est un PDF
    texte et l'autre un scan nommé à la main.
    """
    if not act_number:
        return None
    flat = re.sub(r"[^0-9A-Za-z]", "", act_number).upper()
    flat = re.sub(r"^0+(?=\d)", "", flat)
    return flat or None


def _extract_date(text: str) -> Optional[str]:
    """
    Date de l'acte. Les formes « du 4 septembre 2013 » et « of 23 December 2024 »
    sont privilégiées : elles suivent la désignation de l'acte, là où une date
    nue peut être un tampon d'enregistrement ou un numéro mal lu.
    """
    plain = _strip_accents(text)
    anchored = re.search(r"\b(?:du|le|of|dated|on)\s+(.{0,40})", plain, re.I)
    scopes = [anchored.group(1)] if anchored else []
    scopes.append(plain)

    for scope in scopes:
        match = _DATE_TEXT.search(scope)
        if match:
            month = _MONTHS[match.group(2).lower()]
            return f"{match.group(3)}-{month:02d}-{int(match.group(1)):02d}"

    for scope in scopes:
        match = _DATE_NUM.search(scope)
        if match:
            day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
            if 1 <= month <= 12 and 1 <= day <= 31:
                return f"{year}-{month:02d}-{day:02d}"

    match = _DATE_COMPACT.search(plain)
    if match:
        day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year}-{month:02d}-{day:02d}"
    return None


def _detect_language(head: str, name_hint: str) -> tuple[str, bool]:
    """
    Langue du document et présence des deux langues.

    Beaucoup d'actes camerounais sont publiés en version bilingue dans un même
    PDF ; les traiter comme monolingues fausserait toute mesure FR/EN. Le
    marqueur `FREN` des noms de fichiers du corpus est retenu comme indice.
    """
    text = head or ""
    fr_hits = len(_FR_MARKERS.findall(text))
    en_hits = len(_EN_MARKERS.findall(text))
    name_bilingual = bool(re.search(r"\bFR[\-_ ]?EN\b|\bbilingue\b|\bbilingual\b", name_hint, re.I))
    name_english = bool(re.search(r"\banglais\b|\benglish\b|\b-EN\b", name_hint, re.I))

    bilingual = name_bilingual or (fr_hits >= 1 and en_hits >= 1)
    if bilingual:
        return "fr-en", True
    if en_hits > fr_hits or (fr_hits == en_hits == 0 and name_english):
        return "en", False
    if fr_hits > 0:
        return "fr", False
    return "fr" if not name_english else "en", False


def _extract_title(head: str) -> Optional[str]:
    """
    Intitulé de l'acte : la proposition introduite par « portant », « fixant »,
    « relatif à »… C'est elle qui distingue deux décrets du même jour.
    """
    flat = re.sub(r"\s+", " ", head)
    match = re.search(
        r"\b(portant|fixant|relatif|relative|modifiant|compl[eé]tant|instituant|"
        r"cr[eé]ant|organisant|pr[eé]cisant|rendant|to\s+lay\s+down|on\s+the|"
        r"to\s+organise|to\s+institute)\b(.{10,220}?)(?=\.|\bVu\b|\bLe\s+Pr[eé]sident\b|$)",
        flat,
        re.I,
    )
    if match:
        return re.sub(r"\s+", " ", f"{match.group(1)} {match.group(2)}").strip(" ,;:-")
    first = flat.strip()[:160].strip(" ,;:-")
    return first or None


def _humanize(stem: str) -> str:
    text = re.sub(r"\s*\(\d+\)$", "", stem)
    return re.sub(r"[_\-]+", " ", text).strip()


def _build_slug(
    doc_type: str,
    act_number: Optional[str],
    act_date: Optional[str],
    title: str,
    language: str,
) -> str:
    """
    Nom canonique : type, numéro, date, intitulé abrégé, langue.

    Le numéro et la date viennent en tête parce que c'est ainsi qu'un juriste
    cite un acte, et parce que le tri alphabétique devient alors un tri
    chronologique à l'intérieur d'un type.
    """
    parts = [doc_type]
    if act_number:
        parts.append(slugify(act_number, 40))
    if act_date:
        parts.append(act_date)
    parts.append(slugify(title, 70))
    if language != "fr":
        parts.append(language)
    return slugify("-".join(p for p in parts if p), 150)
