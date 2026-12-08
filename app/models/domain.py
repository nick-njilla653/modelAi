"""
GOV-AI 2.0 — Énumérations et types domaine.
"""
from __future__ import annotations

from enum import Enum


class Language(str, Enum):
    FR = "fr"
    EN = "en"
    UNKNOWN = "unknown"


class UserProfile(str, Enum):
    """
    Style de rédaction d'une réponse. **Pas un droit d'accès.**

    Ces valeurs ne décident de rien d'autre que de la manière d'écrire : elles
    alimentent `prompt_builder`, qui règle le niveau de langue, ce qui est
    explicité et ce qui est tenu pour acquis. Un usager les choisit librement
    sur son interface, et peut en changer d'une question à l'autre.

    La confusion est facile et coûteuse, car « agent » désigne ici une manière
    d'écrire — structurée, avec le fondement légal de chaque étape — et non la
    personne autorisée à administrer le système. Ce qu'un compte a le droit de
    faire est porté par `Role`, qui ne se choisit pas et que l'usager ne voit
    pas dans son composeur. Les deux notions ne doivent jamais se contrôler
    l'une l'autre : un juriste n'a pas plus de droits qu'un citoyen, et un
    administrateur n'écrit pas autrement qu'un autre.
    """

    CITIZEN = "citizen"      # Citoyen
    AGENT = "agent"          # Agent public
    ENTERPRISE = "enterprise"  # Entreprise
    JURIST = "jurist"        # Juriste / magistrat
    UNKNOWN = "unknown"


#: Nom canonique de ce que l'énumération ci-dessus désigne réellement. Le nom
#: historique `UserProfile` est conservé : ses valeurs sont enregistrées dans
#: `sessions.profile_type` et `query_logs.profile`, et le champ `profile` de
#: l'API est déjà employé par l'interface. Renommer l'énumération n'aurait rien
#: changé au comportement et aurait demandé une migration de données.
RedactionStyle = UserProfile


class Role(str, Enum):
    """
    Ce qu'un compte a le droit de faire. **Pas un style de rédaction.**

    Trois rôles, parce que trois responsabilités distinctes se dégagent des
    routes existantes :

      — `USAGER` interroge le corpus et ne voit que ses propres conversations ;
      — `GESTIONNAIRE` ajoute et retire des documents du corpus. C'est une
        responsabilité à part entière : ce qu'il ingère change ce dont tous les
        usagers reçoivent réponse ;
      — `ADMINISTRATEUR` touche au modèle et au système — entraînement,
        bascule de modèle, retour arrière, évaluation, santé détaillée des
        services. Ces pages exposent l'état interne de l'installation et
        peuvent dégrader le service pour tout le monde.

    Les rôles sont **hiérarchiques** : qui administre peut gérer le corpus, qui
    gère le corpus peut interroger. Un rang numérique porte cet ordre, pour que
    l'autorisation s'écrive « au moins ce rang » plutôt qu'une liste de rôles à
    tenir à jour à chaque ajout de route — une liste oubliée ouvre une route,
    un rang oublié la ferme. L'erreur par défaut doit refuser, non permettre.
    """

    USAGER = "usager"
    GESTIONNAIRE = "gestionnaire"
    ADMINISTRATEUR = "administrateur"

    @property
    def rank(self) -> int:
        return _ROLE_RANKS[self]

    def covers(self, required: "Role") -> bool:
        """Vrai si ce rôle satisfait l'exigence `required`."""
        return self.rank >= required.rank


_ROLE_RANKS: dict[Role, int] = {
    Role.USAGER: 10,
    Role.GESTIONNAIRE: 20,
    Role.ADMINISTRATEUR: 30,
}


class JuridicalSystem(str, Enum):
    CIVIL_LAW = "civil_law"
    COMMON_LAW = "common_law"
    OHADA = "ohada"
    CONSTITUTIONAL = "constitutional"
    UNKNOWN = "unknown"


class IntentType(str, Enum):
    FACTUAL = "factual_query"
    PROCEDURAL = "procedural_query"
    NORMATIVE = "normative_query"
    COMPARATIVE = "comparative_query"
    DOCUMENT_REQUEST = "document_request"
    # Vue d'ensemble d'un document entier (« résume le Code pénal ») : insoluble
    # par le retrieval top-k, traitée par parcours structurel du corpus.
    AGGREGATIVE = "aggregative_query"
    # Salutation, remerciement, question sur l'assistant : aucune recherche
    # documentaire n'a de sens, et en déclencher une produit du hors-sujet cité.
    CHITCHAT = "chitchat"
    OUT_OF_SCOPE = "out_of_scope"
    UNKNOWN = "unknown"


class DocumentType(str, Enum):
    CONSTITUTION = "constitution"
    LOI_ORGANIQUE = "loi_organique"
    LOI = "loi"
    ORDONNANCE = "ordonnance"
    DECRET = "decret"
    ARRETE = "arrete"
    CIRCULAIRE = "circulaire"
    NOTE_DE_SERVICE = "note_de_service"
    GUIDE_PROCEDURE = "guide_procedure"
    FORMULAIRE = "formulaire"
    ACTE_OHADA = "acte_ohada"
    CONVENTION = "convention_internationale"
    JURISPRUDENCE = "jurisprudence"
    DOCTRINE = "doctrine"
    AUTRE = "autre"


class IngestionStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"


class ConfidenceLevel(str, Enum):
    HIGH = "high"      # >= 0.8
    MEDIUM = "medium"  # >= 0.6
    LOW = "low"        # >= 0.3
    INSUFFICIENT = "insufficient"  # < 0.3

    @classmethod
    def from_score(cls, score: float) -> "ConfidenceLevel":
        if score >= 0.8:
            return cls.HIGH
        elif score >= 0.6:
            return cls.MEDIUM
        elif score >= 0.3:
            return cls.LOW
        else:
            return cls.INSUFFICIENT


class SafetyFlag(str, Enum):
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    ESCALATION_RECOMMENDED = "ESCALATION_RECOMMENDED"
    CONTRADICTION_DETECTED = "CONTRADICTION_DETECTED"
    OUT_OF_CORPUS = "OUT_OF_CORPUS"
    PROMPT_INJECTION_ATTEMPT = "PROMPT_INJECTION_ATTEMPT"
    UNSUPPORTED_CLAIMS = "UNSUPPORTED_CLAIMS"
    JURIDICAL_DIVERGENCE = "JURIDICAL_DIVERGENCE"


class ChunkStrategy(str, Enum):
    STRUCTURAL = "structural"   # Par article/section (documents structurés)
    FIXED_SIZE = "fixed_size"   # Taille fixe avec overlap
    HYBRID = "hybrid"           # Structural puis fixed si trop grand


class AuditEventType(str, Enum):
    QUERY = "query"
    INGEST = "ingest"
    RETRIEVAL = "retrieval"
    GENERATION = "generation"
    VERIFICATION = "verification"
    SECURITY_FLAG = "security_flag"
    MEMORY_WRITE = "memory_write"
    MEMORY_READ = "memory_read"
    WEB_SEARCH = "web_search"
    ERROR = "error"
