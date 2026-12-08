"""
GOV-AI 2.0 — contrôle des destinations et des téléchargements web.

Registre d'actions : **W01** (contrôler destinations et téléchargements).

## Le défaut corrigé

`site_reader._fetch` appelait `client.get(url, follow_redirects=True)`. La
liste des domaines institutionnels ne gouvernait donc que la **première**
requête : un site autorisé qui répond `302 Location: http://elasticsearch:9200/`
emmenait le lecteur sur l'index interne, et son contenu finissait dans le
contexte d'une réponse. Aucune redirection n'était examinée.

Ce n'est pas une hypothèse d'école pour cette installation : l'application
partage un réseau Docker avec Elasticsearch, Neo4j, Milvus, MinIO et
PostgreSQL, joignables par leur nom d'hôte sans authentification pour la
plupart. S'y ajoutent les adresses de métadonnées des hébergeurs
(`169.254.169.254`), qui délivrent des jetons d'identité à qui sait les
demander.

Trois autres manques du même appel :

  — **aucun contrôle d'adresse**. Un domaine de la liste qui résout vers une
    adresse privée — site compromis, DNS détourné, entrée interne homonyme —
    était suivi sans question ;
  — **le plafond d'octets s'appliquait après coup**. `len(response.content)`
    exige que le corps entier soit déjà en mémoire : une réponse de deux
    gigaoctets était intégralement téléchargée, puis rejetée. L'action W01
    demande d'arrêter le flux « dès la limite d'octets, avant chargement
    complet » ;
  — **le type MIME était vérifié après téléchargement**, pour la même raison.

## Ce que ce module garantit, et ce qu'il ne garantit pas

Il garantit : schéma limité à http/https, hôte résolu et toutes ses adresses
vérifiées publiques, chaque redirection examinée comme une nouvelle
destination, prédicat d'autorisation appliqué à chaque saut, type MIME lu dans
les en-têtes avant le corps, et flux interrompu dès le dépassement du budget.

Il ne garantit pas la résistance au **réassociation DNS** (*DNS rebinding*) :
entre la vérification de l'adresse et la connexion, le résolveur peut rendre
une autre réponse. S'en protéger demande de se connecter à l'adresse vérifiée
en portant le nom dans l'en-tête `Host`, ce qui met la validation du
certificat TLS en défaut et suppose un transport sur mesure. La fenêtre est
étroite et l'attaque exige de contrôler le DNS d'un domaine institutionnel
figurant déjà sur la liste. Le risque est donc **réduit et non supprimé** —
écrit ici pour qu'il soit traité sciemment plutôt que oublié.
"""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib.parse import urlparse

from app.core.logging import get_logger

logger = get_logger(__name__)

#: Seuls schémas admis. `file://` lirait le disque du serveur, `ftp://` et
#: `gopher://` servent de passerelles vers des ports internes, `data:` évite
#: le réseau tout en passant pour une URL.
ALLOWED_SCHEMES = frozenset({"http", "https"})

#: Nombre maximal de redirections suivies. Trois suffisent aux usages légitimes
#: (http→https, ajout de « www », langue) ; au-delà, c'est une chaîne qui
#: cherche à égarer la vérification ou une boucle.
MAX_REDIRECTS = 3

#: Types MIME acceptés pour une page. Lus dans l'en-tête, avant le corps.
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")

#: Noms d'hôtes refusés quelle que soit leur résolution. Les services de cette
#: installation sont joignables par ces noms sur le réseau Docker ; les
#: refuser nommément évite de dépendre du seul contrôle d'adresse, qui ne voit
#: rien d'anormal à une adresse de conteneur tant qu'elle est routable.
FORBIDDEN_HOSTNAMES = frozenset({
    "localhost",
    "elasticsearch",
    "milvus",
    "milvus-standalone",
    "neo4j",
    "ollama",
    "postgres",
    "minio",
    "etcd",
    "govai-api",
    "redis",
    "metadata",
    "metadata.google.internal",
})

#: Suffixes de noms réservés aux usages locaux (RFC 6761 et 8375).
FORBIDDEN_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa", ".localdomain")


class UrlRefused(Exception):
    """Destination refusée. `reason` est destinée au journal, pas à l'usager."""

    def __init__(self, reason: str, url: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.url = url


# ── Contrôle d'une adresse ────────────────────────────────────────────────────

def address_refusal(address: str) -> Optional[str]:
    """
    Motif de refus d'une adresse IP, ou `None` si elle est acceptable.

    Tout ce qui n'est pas une adresse publique routable est refusé, et la
    liste est volontairement exhaustive plutôt que limitée aux plages privées
    connues : le bouclage (127/8, ::1) atteint les services du conteneur, le
    lien-local (169.254/16, fe80::/10) atteint les métadonnées de l'hébergeur,
    le CGNAT (100.64/10) et les plages réservées atteignent des réseaux
    d'opérateur, et l'adresse non spécifiée (0.0.0.0) est interprétée comme le
    bouclage par plusieurs piles réseau.
    """
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return f"adresse illisible : {address!r}"

    if ip.is_unspecified:
        # 0.0.0.0 et :: — plusieurs piles réseau les interprètent comme le
        # bouclage. Testé avant `is_private`, qui les couvre aussi mais les
        # décrirait moins justement.
        return f"adresse non spécifiée, non routable : {address}"
    if ip.is_loopback:
        return f"adresse de bouclage : {address}"
    if ip.is_link_local:
        # Couvre 169.254.0.0/16, d'où les métadonnées d'instance des
        # hébergeurs délivrent des jetons d'identité.
        return f"adresse lien-local : {address}"
    if ip.is_private:
        return f"adresse privée : {address}"
    if ip.is_reserved or ip.is_multicast:
        return f"adresse réservée ou non routable : {address}"

    # 100.64.0.0/10 : partagée entre abonnés (CGNAT). `is_private` ne la
    # couvre pas dans toutes les versions de la bibliothèque standard.
    if ip.version == 4 and ip in ipaddress.ip_network("100.64.0.0/10"):
        return f"adresse partagée d'opérateur : {address}"

    # Une adresse IPv6 qui encapsule une adresse IPv4 doit être jugée sur
    # celle-ci : « ::ffff:127.0.0.1 » est du bouclage écrit autrement.
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        return address_refusal(str(mapped))
    sixtofour = getattr(ip, "sixtofour", None)
    if sixtofour is not None:
        return address_refusal(str(sixtofour))

    return None


def hostname_refusal(hostname: str) -> Optional[str]:
    """Motif de refus tiré du seul nom d'hôte, avant toute résolution."""
    host = (hostname or "").strip().lower().rstrip(".")
    if not host:
        return "hôte absent"
    if host in FORBIDDEN_HOSTNAMES:
        return f"nom d'hôte interne : {host}"
    if host.endswith(FORBIDDEN_HOST_SUFFIXES):
        return f"suffixe réservé à un usage local : {host}"

    # Un hôte écrit directement en adresse IP est jugé comme telle : il ne
    # passe par aucune résolution et contournerait le contrôle suivant.
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return None
    return address_refusal(host.strip("[]"))


def resolve_addresses(hostname: str) -> list[str]:
    """
    Adresses d'un nom d'hôte. Isolée pour être remplaçable dans les tests.

    Ces tests doivent pouvoir éprouver un domaine qui résout vers une adresse
    privée sans dépendre d'un DNS réel ni d'un domaine complice.
    """
    infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    return sorted({info[4][0] for info in infos})


def check_destination(
    url: str,
    resolver: Callable[[str], list[str]] = resolve_addresses,
    hostname_policy: Callable[[str], Optional[str]] = hostname_refusal,
) -> str:
    """
    Vérifie une destination et rend son nom d'hôte, ou lève `UrlRefused`.

    **Toutes** les adresses résolues doivent être publiques, et non seulement
    l'une d'elles : un nom qui porte à la fois une adresse publique et une
    adresse interne serait autrement accepté, alors que la connexion peut
    partir vers l'une ou l'autre selon l'ordre rendu par le résolveur.

    `resolver` et `hostname_policy` sont injectables pour la même raison :
    éprouver ces règles ne doit demander ni DNS réel, ni domaine complice, ni
    serveur public. Un test monte un serveur sur l'adresse de bouclage — que
    la politique refuse à bon droit — et n'ouvre ce seul point d'entrée, les
    destinations de redirection restant jugées par la règle réelle. Les deux
    paramètres gardent leur valeur de production par défaut : aucun appelant
    de l'application ne les renseigne.
    """
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UrlRefused(f"schéma non autorisé : {scheme or 'absent'}", url)

    host = (parsed.hostname or "").lower()
    refusal = hostname_policy(host)
    if refusal is not None:
        raise UrlRefused(refusal, url)

    try:
        addresses = resolver(host)
    except OSError as exc:
        raise UrlRefused(f"résolution impossible : {type(exc).__name__}", url) from exc
    if not addresses:
        raise UrlRefused("aucune adresse résolue", url)

    for address in addresses:
        refusal = address_refusal(address)
        if refusal is not None:
            raise UrlRefused(f"{host} → {refusal}", url)

    return host


# ── Récupération bornée ───────────────────────────────────────────────────────

@dataclass
class Fetched:
    """Résultat d'une récupération acceptée."""

    url: str
    text: str
    content_type: str
    byte_count: int
    #: Chaîne des URL traversées, première incluse. Journalisée : une
    #: redirection légitime se distingue mal d'une tentative sans cette trace.
    redirect_chain: list[str] = field(default_factory=list)


def content_type_refusal(content_type: str) -> Optional[str]:
    """Motif de refus d'un type MIME, lu dans l'en-tête avant le corps."""
    value = (content_type or "").split(";")[0].strip().lower()
    if not value:
        # Un type absent n'est pas un type permis : on ne devine pas le
        # contenu d'une réponse qui refuse de se déclarer.
        return "type de contenu absent"
    if value not in ALLOWED_CONTENT_TYPES:
        return f"type de contenu non autorisé : {value}"
    return None


async def safe_get(
    client,
    url: str,
    *,
    max_bytes: int,
    timeout: float,
    allow: Optional[Callable[[str], bool]] = None,
    resolver: Callable[[str], list[str]] = resolve_addresses,
    hostname_policy: Callable[[str], Optional[str]] = hostname_refusal,
    max_redirects: int = MAX_REDIRECTS,
) -> Optional[Fetched]:
    """
    Récupère une page en examinant chaque destination, et borne le flux.

    `allow` est le prédicat d'autorisation du domaine, fourni par l'appelant —
    `_same_site` pour le lecteur institutionnel. Il est appliqué **à chaque
    saut** et non à la seule URL de départ : c'est précisément ce que
    `follow_redirects=True` rendait impossible.

    Rend `None` lorsque la page n'est pas exploitable (statut d'erreur, type
    MIME écarté, corps trop volumineux) et lève `UrlRefused` lorsque la
    destination est refusée. La distinction compte : le premier cas est banal,
    le second mérite un journal et, répété, un regard.
    """
    import httpx

    chain: list[str] = []
    current = url

    for hop in range(max_redirects + 1):
        host = check_destination(
            current, resolver=resolver, hostname_policy=hostname_policy
        )
        if allow is not None and not allow(current):
            raise UrlRefused(f"destination hors du périmètre autorisé : {host}", current)
        chain.append(current)

        # `follow_redirects=False` : chaque saut repasse par les contrôles
        # ci-dessus. C'est tout l'objet de cette boucle.
        async with client.stream(
            "GET", current, timeout=timeout, follow_redirects=False
        ) as response:
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("location", "")
                if not location:
                    logger.debug("redirection_sans_destination", url=current[:90])
                    return None
                # Une destination relative est résolue contre l'URL courante,
                # puis revérifiée au tour suivant.
                current = str(httpx.URL(current).join(location))
                continue

            if response.status_code >= 400:
                logger.debug(
                    "page_statut_erreur", url=current[:90], status=response.status_code
                )
                return None

            refusal = content_type_refusal(response.headers.get("content-type", ""))
            if refusal is not None:
                logger.debug("page_type_ecarte", url=current[:90], motif=refusal)
                return None

            # Un en-tête `Content-Length` déjà au-delà du budget évite de lire
            # le premier octet. Il n'est pas digne de confiance — il peut
            # mentir ou manquer — d'où le contrôle du flux qui suit.
            declared = response.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > max_bytes:
                logger.debug(
                    "page_trop_volumineuse_annoncee",
                    url=current[:90],
                    annonce=int(declared),
                    plafond=max_bytes,
                )
                return None

            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    # Interruption au dépassement, et non après coup : c'est
                    # l'exigence explicite de l'action W01.
                    logger.info(
                        "flux_interrompu_au_plafond",
                        url=current[:90],
                        lus=total,
                        plafond=max_bytes,
                    )
                    return None
                chunks.append(chunk)

            body = b"".join(chunks)
            encoding = response.encoding or "utf-8"
            try:
                text = body.decode(encoding, errors="replace")
            except LookupError:
                text = body.decode("utf-8", errors="replace")

            return Fetched(
                url=current,
                text=text,
                content_type=response.headers.get("content-type", ""),
                byte_count=total,
                redirect_chain=chain,
            )

    raise UrlRefused(f"plus de {max_redirects} redirections", url)
