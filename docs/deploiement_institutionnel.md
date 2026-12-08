# Déploiement institutionnel

Action **O01** du plan d'audit `output/memoire/audit_2026-11-22`.
État au 8 décembre 2026.

Le contrôle automatisé de ce document est `scripts/admin/check_deployment.py`.
Il constate six points et rend 1 si l'un n'est pas tenu. **Il ne certifie
rien** : un déploiement qui le passe est conforme à six exigences nommées,
dont la liste tient dans un écran.

```powershell
docker compose exec govai-api python scripts/admin/check_deployment.py
```

## 1. Secrets hors dépôt

`docker-compose.yml` portait en clair les mots de passe de PostgreSQL, de
Neo4j et de MinIO, et `.env.example` les recopiait.
Ce n'étaient pas des exemples : c'étaient les secrets **réellement en
service**, et ils ont été poussés sur un dépôt public.

Désormais le compose les exige de l'environnement par `${VAR:?}` : la pile
refuse de démarrer plutôt que de tourner avec un secret par défaut, et
l'erreur nomme la variable manquante. `.env.example` ne porte que des
variables vides.

Un piège rencontré : Milvus ne recevait aucun identifiant MinIO et employait
donc les valeurs par défaut de sa propre configuration — les mêmes que
celles du compose. Sortir le secret du dépôt sans les lui transmettre coupe son
accès au stockage de ses vecteurs. Les deux variables lui sont passées
explicitement.

**À faire avant tout déploiement réel.** Les secrets qui ont été publiés sont
compromis, quelles qu'en soient les valeurs actuelles :

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Et les quatre comptes de développement (`nicol`, `corpus1`, `agent1`,
`agent2`) portent des mots de passe d'essai, connus de qui a suivi la mise en
place. Pour que le contrôle de configuration les refuse, inscrivez-les — un
par ligne — dans `metadata/mots_de_passe_refuses.txt`, qui est hors dépôt :
une liste de refus écrite dans le code serait une liste d'identifiants
ajoutée au dépôt, c'est-à-dire le défaut que cette action corrige.
Sans ce fichier, le contrôle se rabat sur les secrets de la configuration
courante.

## 2. Ports : le nécessaire seulement

Dix ports étaient publiés sur `0.0.0.0` : PostgreSQL 5432, Elasticsearch 9200,
Neo4j 7474 et 7687, Ollama 11434, MinIO 9000 et 9001, Milvus 19530 et 9091, et
l'API 8000. Elasticsearch, Neo4j, Milvus et Ollama n'exigent aucune
authentification dans cette configuration : toute machine du réseau pouvait
lire les index, le graphe et interroger le modèle.

Le fichier de base ne publie plus que **8000**. Les services se joignent entre
eux par le réseau Docker, qui n'a besoin d'aucune publication.

Pour inspecter un service en développement, une surcouche les expose sur la
boucle locale seulement :

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```

PostgreSQL n'y figure pas : son port n'est utile à aucun client extérieur, et
`docker compose exec postgres psql` suffit. Sur la machine de développement,
Windows refuse d'ailleurs de lier `127.0.0.1:5432` — la plage est réservée —
ce qui a rendu l'omission évidente plutôt que théorique.

## 3. Versions fixées

`ollama/ollama:latest` et `curlimages/curl:latest` sont devenus `0.5.7` et
`8.11.1`. Un tag flottant rend le déploiement irreproductible : la pile du
mois prochain n'est pas celle qui a été éprouvée, et un incident ne peut pas
être rejoué sur la version qui l'a produit.

Les empreintes (`@sha256:…`) ne sont pas encore posées. Fixer le tag enlève le
plus gros du risque ; fixer l'empreinte le supprime, au prix d'une mise à jour
manuelle à chaque correctif de sécurité des images de base. À décider par
l'exploitant, pas à son insu.

## 4. Identités

Trois rôles hiérarchiques — `usager`, `gestionnaire`, `administrateur` — et le
cloisonnement des 33 routes de l'API. Voir l'action M01.

Le premier compte naît hors ligne, afin qu'aucune route ne permette jamais de
se donner un rôle :

```powershell
docker compose exec govai-api python scripts/admin/create_account.py --username nom --role administrateur
```

## 5. Journalisation minimale

La table `audit_events`, le modèle et le service existaient depuis le
Sprint 1. La docstring annonçait « Implémente la contrainte C10
(traçabilité) ». L'appel de persistance était **commenté** —
`# await self._persist_to_db(event)` — et `select count(*)` rendait **0** après
des mois d'usage. La traçabilité n'existait qu'en journal de sortie standard,
perdu au redémarrage du conteneur.

Elle est maintenant écrite, et minimale : type d'événement, conversation,
horodatage, et une charge utile où la question figure par son **empreinte
tronquée et sa longueur**, jamais son texte. Un journal d'audit qui
conserverait les questions rassemblerait au même endroit ce que chacun a
demandé à l'administration — il serait lui-même un risque.

Exception assumée : un événement de sécurité conserve un aperçu de 100
caractères. C'est la pièce qui rend une tentative d'injection analysable, et
sans elle le journal constate sans permettre de comprendre.

Un échec d'écriture ne fait pas échouer la requête : refuser de répondre parce
que l'audit est indisponible rendrait le service tributaire de sa propre
journalisation. L'échec est journalisé en erreur, pour qu'une perte de
traçabilité se voie.

## 6. Souveraineté : ce que le LLM local n'établit pas

**Faire tourner le modèle sur la machine de l'institution ne rend pas le
système souverain.** C'est l'inférence que la validation de l'action O01
interdit explicitement, et elle est tentante : le modèle est local, donc les
données ne sortent pas, donc tout est maîtrisé. Les trois maillons sont faux.

Ce que l'exécution locale établit réellement : **le texte des questions et des
réponses ne quitte pas l'installation pendant l'inférence.** C'est beaucoup, et
c'est tout.

Ce qu'elle n'établit pas :

| Ce qu'on croit acquis | Ce qu'il en est |
| --- | --- |
| Les données ne sortent pas | La recherche web, quand elle est activée, envoie la question à DuckDuckGo. Le lecteur institutionnel sort vers les sites officiels. Six destinations sont inventoriées au §7. |
| Le modèle est maîtrisé | `qwen2.5:7b-instruct` est entraîné par Alibaba Cloud, sur un corpus que l'institution ne connaît pas et ne peut pas auditer. Ses biais, ses lacunes et ses refus viennent d'ailleurs. |
| La chaîne est autonome | Les poids viennent de `registry.ollama.ai`, le reranker de `huggingface.co`, les images de Docker Hub et de `quay.io`. Un premier démarrage sans accès à ces hôtes échoue. |
| Les réponses sont fiables | Elles sont ancrées sur un corpus de 277 fichiers indexables, dont la couverture est documentée dans `docs/corpus/README.md` §8 : les 26 questions d'évaluation portent sur la justice pénale, qui ne compte que 4 fichiers. |
| Le système est sûr | 30 % des injections indirectes mesurées réussissent (`docs/lot_L2_web_et_injections.md` §3). La substitution de données autoritaire n'a pas de remède dans ce lot. |

Une affirmation de souveraineté devrait porter sur la maîtrise du corpus, du
modèle, de l'hébergement et de la chaîne d'approvisionnement. Trois des quatre
ne sont pas tenus ici, et le mémoire ne doit pas conclure le contraire de ce
que l'installation permet.

## 7. Flux web sortants

Inventaire tenu dans `scripts/admin/check_deployment.py`, que le contrôle
affiche. Un pare-feu institutionnel n'a besoin d'ouvrir que ces destinations,
et seulement si la recherche web est souhaitée :

| Destination | Pourquoi |
| --- | --- |
| `duckduckgo.com`, `html.duckduckgo.com`, `lite.duckduckgo.com` | recherche web, quand elle est activée |
| domaines institutionnels camerounais | lecture directe des sites officiels ; liste close dans `official_sources.py` |
| `huggingface.co` | reranker, au premier démarrage seulement |
| `ollama.com`, `registry.ollama.ai` | poids des modèles, au premier démarrage seulement |

Les destinations sont contrôlées à l'exécution : chaque redirection est
réexaminée, et toute adresse privée, de bouclage ou de lien-local est refusée
(action W01).

**Pour un déploiement sans sortie réseau** : laisser `WEB_SEARCH_ENABLED=false`
et préparer les modèles sur une machine connectée, puis transporter les volumes
`ollama_data` et `govai_storage`. Les deux premiers démarrages sont les seuls à
exiger un accès sortant.

## 8. Sauvegarde et restauration isolée

La validation demande une « restauration de sauvegarde isolée ». Quatre états
sont à sauvegarder, et ils ne se valent pas :

| État | Volume | Reconstituable ? |
| --- | --- | --- |
| PostgreSQL | `postgres_data` | **non** — source de vérité : textes, comptes, conversations, audit |
| Provenance du corpus | `metadata/corpus/` (dans le dépôt) | **non** — 547 noms d'origine |
| Milvus, Elasticsearch | `milvus_data`, `elasticsearch_data` | oui, depuis PostgreSQL (`scripts/ingest/repair_stores.py --reindex-missing`) |
| Neo4j | `neo4j_data` | oui, depuis PostgreSQL |
| Poids des modèles | `ollama_data`, `govai_storage` | oui, par téléchargement |

Sauvegarde :

```powershell
docker compose exec -T postgres pg_dump -U govai -Fc govai2 > sauvegarde_govai2.dump
```

**Restauration isolée** — sur une pile neuve, détachée de la production, afin
de vérifier que la sauvegarde est exploitable et non seulement présente :

```powershell
docker compose -p govai2-restauration up -d postgres
```

```powershell
docker compose -p govai2-restauration exec -T postgres pg_restore -U govai -d govai2 --clean --if-exists < sauvegarde_govai2.dump
```

Puis reconstruire les index depuis la source de vérité et vérifier la
concordance :

```powershell
docker compose exec govai-api python scripts/ingest/repair_stores.py --reindex-missing --apply
```

```powershell
docker compose exec govai-api python scripts/ingest/reconcile_stores.py
```

La réconciliation rend 0 si les trois stockages concordent et que le périmètre
conversationnel est étanche. **Une sauvegarde non restaurée n'est pas une
sauvegarde** : c'est le seul contrôle qui distingue les deux.

## 9. Scénario d'incident

Le scénario que la validation demande, écrit pour être rejoué.

**Hypothèse** : un jeton d'administrateur a fui, ou un document hostile a été
versé au corpus.

1. **Constater.** Les événements signalés sont indexés :

   ```powershell
   docker compose exec -T postgres psql -U govai -d govai2 -c "select created_at, event_type, session_id, payload_json->>'flag' from audit_events where is_flagged order by created_at desc limit 50;"
   ```

2. **Couper l'accès sans arrêter le service.** Désactiver le compte plutôt que
   le supprimer : les conversations et les journaux renvoient à son
   identifiant, et le supprimer rendrait anonymes des traces que l'audit doit
   pouvoir rattacher.

   ```powershell
   docker compose exec govai-api python -c "import asyncio; from app.services.auth import user_service as u; asyncio.run(u.set_active('<identifiant>', False))"
   ```

3. **Invalider les jetons en circulation.** Changer `JWT_SECRET_KEY` dans
   `.env` et redémarrer l'API : tous les jetons émis deviennent illisibles.
   C'est brutal — chacun doit se reconnecter — et c'est le seul moyen, les
   jetons étant sans état.

4. **Retirer un document du corpus**, en vérifiant que les trois stockages
   suivent. La route rend l'issue par stockage, et n'annonce `deleted` que si
   chacun a confirmé :

   ```powershell
   curl -X DELETE http://localhost:8000/api/v1/ingest/<doc_id> -H "Authorization: Bearer <jeton>"
   ```

5. **Vérifier qu'il ne reste rien.** Jusqu'au 4 décembre 2026, une suppression
   ne retirait rien d'Elasticsearch : la requête portait sur un champ
   inexistant et rendait 200. Quatre chunks de documents supprimés en août
   restaient interrogeables trois mois plus tard.

   ```powershell
   docker compose exec govai-api python scripts/ingest/reconcile_stores.py
   ```

6. **Consigner.** La date d'incident, les comptes touchés, les documents
   retirés, et l'état de la réconciliation après coup. Le journal d'audit
   garde la trace des événements ; il ne garde pas la décision prise.

## 10. Ce qui reste ouvert

- Les empreintes d'images (`@sha256:`) ne sont pas posées (§3).
- Les conteneurs tournent en `root` : aucun `user:` n'est déclaré. Un
  utilisateur non privilégié par service demande de revoir les droits sur les
  volumes, et n'a pas été fait.
- Le chiffrement au repos des volumes relève de l'hôte et n'est pas traité.
- TLS n'est pas terminé par l'application : un relais inverse est à prévoir,
  l'API servant en HTTP clair sur 8000.
- 30 % des injections indirectes mesurées réussissent
  (`docs/lot_L2_web_et_injections.md`).
- La réassociation DNS n'est pas couverte par le contrôle des destinations
  (action W01).
