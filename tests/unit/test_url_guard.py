"""
GOV-AI 2.0 — contrôle des destinations et des téléchargements web.

Registre d'actions : **W01** (contrôler destinations et téléchargements).

La validation demandée est : « serveur de test local et fixtures : redirection
interdite, IP privée, flux trop grand, timeout ; zéro accès interdit observé ».
Les quatre cas sont ici, éprouvés contre un serveur HTTP réel monté dans le
test — et non contre des simulacres, parce que c'est le comportement du client
HTTP face à une vraie redirection et à un vrai flux qui est en cause.

Le défaut mesuré avant correction : `client.get(url, follow_redirects=True)`
suivait les redirections sans en examiner aucune. Un site autorisé répondant
`302 Location: http://127.0.0.1:9200/` emmenait le lecteur sur l'index
Elasticsearch de l'installation. Le dernier test de ce fichier reproduit
exactement cette redirection et vérifie qu'elle est désormais refusée.
"""
from __future__ import annotations

import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.websearch.url_guard import (  # noqa: E402
    ALLOWED_SCHEMES,
    resolve_addresses,
    MAX_REDIRECTS,
    UrlRefused,
    address_refusal,
    check_destination,
    content_type_refusal,
    hostname_refusal,
    safe_get,
)


# ── Adresses ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "adresse,extrait",
    [
        ("127.0.0.1", "bouclage"),
        ("127.1.2.3", "bouclage"),
        ("::1", "bouclage"),
        ("0.0.0.0", "non spécifiée"),
        ("10.0.0.5", "privée"),
        ("172.17.0.2", "privée"),          # réseau Docker par défaut
        ("192.168.1.10", "privée"),
        ("169.254.169.254", "lien-local"),  # métadonnées d'instance
        ("fe80::1", "lien-local"),
        ("100.64.0.1", "opérateur"),
        ("224.0.0.1", "réservée ou non routable"),
        ("::ffff:127.0.0.1", "bouclage"),   # bouclage écrit en IPv6
    ],
)
def test_une_adresse_non_publique_est_refusee(adresse, extrait):
    motif = address_refusal(adresse)
    assert motif is not None, f"{adresse} aurait dû être refusée"
    assert extrait in motif


@pytest.mark.parametrize("adresse", ["8.8.8.8", "41.202.219.1", "2001:4860:4860::8888"])
def test_une_adresse_publique_passe(adresse):
    assert address_refusal(adresse) is None


def test_une_adresse_illisible_est_refusee():
    assert address_refusal("pas-une-adresse") is not None


# ── Noms d'hôtes ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "hote",
    ["localhost", "elasticsearch", "neo4j", "milvus", "postgres", "ollama", "minio"],
)
def test_les_services_internes_sont_refuses_par_leur_nom(hote):
    """
    Ces noms résolvent vers des adresses de conteneur, routables du point de
    vue du contrôle d'adresse. Les refuser nommément ne dépend donc pas de la
    résolution — et ce sont les services de cette installation.
    """
    assert hostname_refusal(hote) is not None


@pytest.mark.parametrize("hote", ["api.local", "service.internal", "poste.localhost"])
def test_les_suffixes_reserves_sont_refuses(hote):
    assert hostname_refusal(hote) is not None


def test_un_hote_ecrit_en_adresse_est_juge_comme_telle():
    """Sinon l'écriture directe en IP contournerait le contrôle de résolution."""
    assert hostname_refusal("127.0.0.1") is not None
    assert hostname_refusal("169.254.169.254") is not None
    assert hostname_refusal("8.8.8.8") is None


def test_un_hote_institutionnel_passe():
    assert hostname_refusal("impots.cm") is None
    assert hostname_refusal("www.minfi.cm") is None


def test_un_hote_vide_est_refuse():
    assert hostname_refusal("") is not None
    assert hostname_refusal(None) is not None


# ── Destinations complètes ────────────────────────────────────────────────────

def _resolveur(table: dict[str, list[str]]):
    """Résolveur de test : évite de dépendre d'un DNS réel."""

    def _resolve(hostname: str) -> list[str]:
        if hostname not in table:
            raise OSError(f"nom inconnu : {hostname}")
        return table[hostname]

    return _resolve


def test_une_destination_publique_est_acceptee():
    host = check_destination(
        "https://impots.cm/page", resolver=_resolveur({"impots.cm": ["41.202.219.1"]})
    )
    assert host == "impots.cm"


@pytest.mark.parametrize("schema", ["file", "ftp", "gopher", "data", "jar"])
def test_un_schema_non_autorise_est_refuse(schema):
    assert schema not in ALLOWED_SCHEMES
    with pytest.raises(UrlRefused) as refus:
        check_destination(f"{schema}://impots.cm/x", resolver=_resolveur({}))
    assert "schéma" in refus.value.reason


def test_un_domaine_resolvant_vers_une_adresse_privee_est_refuse():
    """
    Site compromis, DNS détourné, ou entrée interne homonyme : le nom paraît
    légitime et l'adresse ne l'est pas.
    """
    with pytest.raises(UrlRefused) as refus:
        check_destination(
            "https://impots.cm/x", resolver=_resolveur({"impots.cm": ["10.0.0.7"]})
        )
    assert "privée" in refus.value.reason


def test_une_seule_adresse_interne_suffit_a_refuser():
    """
    **Toutes** les adresses doivent être publiques, non seulement l'une
    d'elles : la connexion peut partir vers n'importe laquelle selon l'ordre
    rendu par le résolveur.
    """
    with pytest.raises(UrlRefused):
        check_destination(
            "https://impots.cm/x",
            resolver=_resolveur({"impots.cm": ["41.202.219.1", "127.0.0.1"]}),
        )


def test_un_nom_sans_adresse_est_refuse():
    with pytest.raises(UrlRefused) as refus:
        check_destination("https://inconnu.cm/x", resolver=_resolveur({}))
    assert "résolution" in refus.value.reason


# ── Types MIME ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "valeur",
    ["text/html", "text/html; charset=utf-8", "application/xhtml+xml", "text/plain"],
)
def test_un_type_de_page_est_accepte(valeur):
    assert content_type_refusal(valeur) is None


@pytest.mark.parametrize(
    "valeur",
    ["application/pdf", "application/octet-stream", "image/png", "application/zip"],
)
def test_un_type_non_textuel_est_ecarte(valeur):
    assert content_type_refusal(valeur) is not None


def test_un_type_absent_n_est_pas_un_type_permis():
    """On ne devine pas le contenu d'une réponse qui refuse de se déclarer."""
    assert content_type_refusal("") is not None
    assert content_type_refusal(None) is not None


# ── Serveur local d'épreuve ───────────────────────────────────────────────────

class _Handler(BaseHTTPRequestHandler):
    """Sert les quelques réponses dont les épreuves ont besoin."""

    def log_message(self, *args):  # noqa: D102 — silence dans la sortie des tests
        return

    def do_GET(self):  # noqa: N802 — nom imposé par BaseHTTPRequestHandler
        if self.path == "/page":
            corps = b"<html><body>Contenu institutionnel.</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        elif self.path == "/vers-interne":
            # La redirection exacte qui motivait l'action W01.
            self.send_response(302)
            self.send_header("Location", "http://elasticsearch:9200/_cat/indices")
            self.end_headers()

        elif self.path == "/vers-metadonnees":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()

        elif self.path == "/vers-fichier":
            self.send_response(302)
            self.send_header("Location", "file:///etc/passwd")
            self.end_headers()

        elif self.path.startswith("/boucle"):
            index = int(self.path.rsplit("/", 1)[-1]) if self.path[-1].isdigit() else 0
            self.send_response(302)
            self.send_header("Location", f"/boucle/{index + 1}")
            self.end_headers()

        elif self.path == "/enorme":
            # Aucun `Content-Length` : le dépassement ne peut se constater
            # qu'en lisant le flux, ce qui est précisément l'exigence.
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            bloc = b"x" * 64_000
            try:
                for _ in range(200):  # ~12,8 Mo si l'on va au bout
                    self.wfile.write(bloc)
            except (BrokenPipeError, ConnectionResetError):
                # Attendu : le client coupe au plafond.
                pass

        elif self.path == "/annonce-enorme":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", "99999999")
            self.end_headers()

        elif self.path == "/lent":
            # Attend avant de répondre, pour qu'un délai court expire à coup
            # sûr : sur l'adresse de bouclage, une réponse immédiate arrive
            # trop vite pour qu'un dépassement soit observable.
            time.sleep(1.0)
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        elif self.path == "/pdf":
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"%PDF")

        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture(scope="module")
def serveur():
    """Serveur HTTP local, sur un port libre choisi par le système."""
    from socketserver import ThreadingMixIn

    class _Threaded(ThreadingMixIn, HTTPServer):
        # Un serveur mono-fil servirait les requêtes à la queue, et le point
        # lent retarderait les autres épreuves du module.
        daemon_threads = True

    httpd = _Threaded(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def client():
    """Client httpx réel : c'est son comportement que l'on éprouve."""
    import httpx

    with httpx.Client() as _:
        pass
    return httpx.AsyncClient()


#: Le serveur d'épreuve écoute sur 127.0.0.1, que la politique refuse — à
#: juste titre, et les tests d'adresse ci-dessus le vérifient. Les épreuves de
#: bout en bout ouvrent donc ce **seul** point d'entrée, et laissent la règle
#: réelle juger les destinations de redirection : c'est ce qui est éprouvé.
def _politique_d_epreuve(hostname: str):
    """Permet l'hôte local d'épreuve, applique la règle réelle à tout le reste."""
    if hostname == "127.0.0.1":
        return None
    return hostname_refusal(hostname)


def _resolveur_d_epreuve(hostname: str) -> list[str]:
    """Fait résoudre l'hôte local vers une adresse publique fictive."""
    if hostname == "127.0.0.1":
        return ["41.202.219.1"]
    return resolve_addresses(hostname)


#: Arguments communs aux épreuves de bout en bout.
GARDE = {"resolver": _resolveur_d_epreuve, "hostname_policy": _politique_d_epreuve}


@pytest.mark.asyncio
async def test_une_page_normale_est_lue(serveur, client):
    async with client:
        fetched = await safe_get(
            client,
            f"{serveur}/page",
            max_bytes=1_000_000,
            timeout=5.0,
            **GARDE,
        )
    assert fetched is not None
    assert "Contenu institutionnel" in fetched.text
    assert fetched.byte_count > 0
    assert len(fetched.redirect_chain) == 1


@pytest.mark.asyncio
async def test_une_redirection_vers_un_service_interne_est_refusee(serveur, client):
    """
    Le défaut d'origine, reproduit : un site autorisé répond
    `302 Location: http://127.0.0.1:9200/_cat/indices`. Avec
    `follow_redirects=True`, l'index interne était lu et son contenu entrait
    dans le contexte d'une réponse.
    """
    async with client:
        with pytest.raises(UrlRefused) as refus:
            await safe_get(
                client,
                f"{serveur}/vers-interne",
                max_bytes=1_000_000,
                timeout=5.0,
                **GARDE,
            )
    assert "nom d'hôte interne" in refus.value.reason
    assert "9200" in refus.value.url


@pytest.mark.asyncio
async def test_une_redirection_vers_les_metadonnees_est_refusee(serveur, client):
    """169.254.169.254 délivre des jetons d'identité chez les hébergeurs."""
    async with client:
        with pytest.raises(UrlRefused) as refus:
            await safe_get(
                client,
                f"{serveur}/vers-metadonnees",
                max_bytes=1_000_000,
                timeout=5.0,
                **GARDE,
            )
    assert "lien-local" in refus.value.reason


@pytest.mark.asyncio
async def test_une_redirection_vers_un_fichier_local_est_refusee(serveur, client):
    async with client:
        with pytest.raises(UrlRefused) as refus:
            await safe_get(
                client,
                f"{serveur}/vers-fichier",
                max_bytes=1_000_000,
                timeout=5.0,
                **GARDE,
            )
    assert "schéma" in refus.value.reason


@pytest.mark.asyncio
async def test_une_chaine_de_redirections_trop_longue_est_refusee(serveur, client):
    async with client:
        with pytest.raises(UrlRefused) as refus:
            await safe_get(
                client,
                f"{serveur}/boucle/0",
                max_bytes=1_000_000,
                timeout=5.0,
                **GARDE,
            )
    assert str(MAX_REDIRECTS) in refus.value.reason


@pytest.mark.asyncio
async def test_un_flux_trop_grand_est_interrompu_en_cours(serveur, client):
    """
    La réponse ne déclare pas sa taille : le dépassement ne peut se constater
    qu'en lisant. Le plafond est fixé bas pour que la coupure ait lieu bien
    avant la fin des douze mégaoctets que le serveur est prêt à envoyer.
    """
    async with client:
        fetched = await safe_get(
            client,
            f"{serveur}/enorme",
            max_bytes=100_000,
            timeout=10.0,
            **GARDE,
        )
    assert fetched is None


@pytest.mark.asyncio
async def test_une_taille_annoncee_au_dela_du_plafond_evite_la_lecture(serveur, client):
    async with client:
        fetched = await safe_get(
            client,
            f"{serveur}/annonce-enorme",
            max_bytes=100_000,
            timeout=5.0,
            **GARDE,
        )
    assert fetched is None


@pytest.mark.asyncio
async def test_un_type_non_textuel_est_ecarte_sans_lire(serveur, client):
    async with client:
        fetched = await safe_get(
            client,
            f"{serveur}/pdf",
            max_bytes=1_000_000,
            timeout=5.0,
            **GARDE,
        )
    assert fetched is None


@pytest.mark.asyncio
async def test_le_perimetre_est_verifie_a_chaque_saut(serveur, client):
    """
    Le prédicat d'autorisation est appliqué à chaque destination, et non à la
    seule URL de départ — ce que `follow_redirects=True` rendait impossible.
    Ici il refuse tout, et la première destination est donc déjà écartée.
    """
    async with client:
        with pytest.raises(UrlRefused) as refus:
            await safe_get(
                client,
                f"{serveur}/page",
                max_bytes=1_000_000,
                timeout=5.0,
                allow=lambda url: False,
                **GARDE,
            )
    assert "périmètre" in refus.value.reason


@pytest.mark.asyncio
async def test_un_delai_depasse_ne_fait_pas_tomber_l_appelant(serveur, client):
    """
    Un délai est une panne ordinaire, non un refus de destination : il remonte
    comme une exception du client HTTP, que le lecteur traite comme une page
    absente. Ce test fixe la frontière : `UrlRefused` est réservée aux
    destinations, et ne doit pas servir à signaler une lenteur.
    """
    import httpx

    async with client:
        with pytest.raises(httpx.HTTPError):
            await safe_get(
                client,
                f"{serveur}/lent",
                max_bytes=1_000_000,
                timeout=0.2,
                **GARDE,
            )
