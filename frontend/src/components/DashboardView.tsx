/**
 * Tableau de bord des indicateurs du système. Réservé à l'administrateur.
 *
 * ## Les formes, et pourquoi celles-là
 *
 * La plupart de ces indicateurs sont **une valeur courante** : un effectif de
 * documents, une latence médiane, un taux. Leur forme est donc la tuile de
 * statistique, et non un graphique à une barre — une barre seule n'ajoute
 * rien à un nombre, elle l'habille.
 *
 * Trois exceptions, chacune pour une raison :
 *
 *   — les **taux à atteindre** (attaques réussies, refus indus, provenance
 *     établie) sont des rapports à une cible : forme de jauge, piste d'une
 *     seule teinte, cible marquée ;
 *   — la **décomposition du temps** par étape de l'orchestrateur est un
 *     part-à-tout qu'on veut comparer : barres horizontales classées, une
 *     seule teinte, la plus longue en haut. Les comparer sur une ligne de
 *     base commune se lit plus exactement que des segments bout à bout ;
 *   — la **concordance des stockages** est un tableau : quatre colonnes par
 *     stockage, et un tableau les donne toutes sans rien cacher.
 *
 * Aucune palette catégorielle n'est employée : il n'y a jamais plusieurs
 * séries à distinguer par la couleur. Une seule teinte pour la magnitude, et
 * les couleurs d'état — bon, alerte, mauvais — réservées aux états, toujours
 * accompagnées d'un mot et jamais seules porteuses du sens.
 *
 * ## Ce que l'écran ne fait pas
 *
 * Il ne comble aucun vide. Une valeur nulle s'affiche « non mesuré » avec son
 * motif, parce qu'afficher 0 sur zéro mesure se lirait comme un résultat —
 * convention du lot L1. Et chaque taux porte son dénominateur : « 30 % » ne
 * dit pas s'il s'agit de 3 cas sur 10 ou de 300 sur 1 000.
 */
import { useCallback, useEffect, useState } from "react";

import * as api from "../api";
import { IconChart, IconPulse } from "../icons";
import type { EtapeOrchestrateur, Indicateur, MetricsOverview } from "../types";

/** Un indicateur est-il mesuré ? */
function estMesure(i: Indicateur | unknown): i is Indicateur {
  return (
    typeof i === "object" &&
    i !== null &&
    "valeur" in i &&
    (i as Indicateur).valeur !== null &&
    (i as Indicateur).valeur !== undefined
  );
}

function motifDe(i: unknown): string {
  if (typeof i === "object" && i !== null && "motif" in i) {
    return String((i as Indicateur).motif ?? "non mesuré");
  }
  return "non mesuré";
}

/** Met en forme une valeur selon son unité, sans arrondir à tort. */
function formate(i: Indicateur): string {
  const v = i.valeur;
  if (typeof v === "string") return v;
  if (typeof v !== "number") return "—";
  if (i.unite === "part") return `${(v * 100).toFixed(1)} %`;
  if (i.unite === "ms") return v >= 10_000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`;
  if (i.unite === "score") return v.toFixed(3);
  return v.toLocaleString("fr-FR");
}

/** Dénominateur lisible, quand il éclaire la valeur. */
function base(i: Indicateur): string | null {
  if (i.numerateur != null && i.denominateur != null) {
    return `${i.numerateur} sur ${i.denominateur}`;
  }
  if (i.denominateur != null) return `sur ${i.denominateur}`;
  return null;
}

interface TuileProps {
  titre: string;
  indicateur: Indicateur | unknown;
  /** Vrai si une valeur basse est souhaitable (taux d'attaques, latence). */
  basMieux?: boolean;
}

/**
 * Tuile de statistique : la valeur, son assise, sa source.
 *
 * Pas de graphique à une barre : la forme d'une valeur unique est le nombre.
 */
function Tuile({ titre, indicateur, basMieux }: TuileProps) {
  if (!estMesure(indicateur)) {
    return (
      <div className="kpi-tile kpi-absent">
        <span className="kpi-title">{titre}</span>
        <span className="kpi-value kpi-value-absent">non mesuré</span>
        <span className="kpi-note">{motifDe(indicateur)}</span>
      </div>
    );
  }
  const i = indicateur;
  const assise = base(i);
  const cibleAtteinte =
    i.cible != null && typeof i.valeur === "number"
      ? basMieux
        ? i.valeur <= i.cible
        : i.valeur >= i.cible
      : null;

  return (
    <div className="kpi-tile">
      <span className="kpi-title">{titre}</span>
      <span className="kpi-value">{formate(i)}</span>
      {assise && <span className="kpi-base">{assise}</span>}
      {cibleAtteinte !== null && (
        <span className={`kpi-target ${cibleAtteinte ? "ok" : "ko"}`}>
          {/* Le mot porte l'état ; la couleur l'accompagne sans le porter
              seule, pour rester lisible sans distinction des teintes. */}
          {cibleAtteinte ? "cible tenue" : "cible non tenue"}
          {i.cible != null && ` (${(i.cible * 100).toFixed(0)} %)`}
        </span>
      )}
      {i.source && <span className="kpi-note">{i.source}</span>}
    </div>
  );
}

/**
 * Jauge : un rapport contre sa limite, piste d'une seule teinte.
 *
 * Préférée au camembert de deux parts, qui demande de comparer deux angles
 * pour lire un rapport qu'une longueur donne directement.
 */
function Jauge({ titre, indicateur, basMieux }: TuileProps) {
  if (!estMesure(indicateur) || typeof indicateur.valeur !== "number") {
    return <Tuile titre={titre} indicateur={indicateur} basMieux={basMieux} />;
  }
  const part = Math.max(0, Math.min(1, indicateur.valeur));
  const assise = base(indicateur);
  const mauvais = basMieux ? part > 0.05 : part < 0.8;

  return (
    <div className="kpi-tile">
      <span className="kpi-title">{titre}</span>
      <span className="kpi-value">{formate(indicateur)}</span>
      <span className="meter" role="img" aria-label={`${formate(indicateur)} ${titre}`}>
        <span
          className={`meter-fill${mauvais ? " alerte" : ""}`}
          style={{ width: `${part * 100}%` }}
        />
      </span>
      {assise && <span className="kpi-base">{assise}</span>}
      {indicateur.source && <span className="kpi-note">{indicateur.source}</span>}
    </div>
  );
}

/**
 * Décomposition du temps par étape : barres horizontales classées.
 *
 * Une seule teinte — les étapes ne sont pas des identités à distinguer, c'est
 * leur magnitude qui est le sujet. La plus longue en haut : c'est celle qu'on
 * vient chercher.
 */
function Etapes({ etapes, total }: { etapes: EtapeOrchestrateur[]; total?: number }) {
  if (etapes.length === 0) return null;
  const maximum = Math.max(...etapes.map((e) => e.duree_ms), 1);

  return (
    <div className="stage-bars">
      {etapes.map((etape) => {
        const part = etape.duree_ms / maximum;
        const partDuTotal = total ? etape.duree_ms / total : null;
        return (
          <div
            className="stage-row"
            key={etape.etape}
            title={
              `${etape.etape} — ${(etape.duree_ms / 1000).toFixed(1)} s` +
              (partDuTotal ? ` (${(partDuTotal * 100).toFixed(0)} % du total)` : "")
            }
          >
            <span className="stage-name">{etape.etape}</span>
            <span className="stage-track">
              <span className="stage-fill" style={{ width: `${Math.max(part * 100, 1.5)}%` }} />
            </span>
            {/* Valeur au bout de la barre, et sur celle-là seulement : un
                nombre sur chaque point ne se lit plus. */}
            <span className="stage-value">{(etape.duree_ms / 1000).toFixed(1)} s</span>
          </div>
        );
      })}
    </div>
  );
}

export function DashboardView() {
  const [donnees, setDonnees] = useState<MetricsOverview | null>(null);
  const [erreur, setErreur] = useState<string | null>(null);
  const [chargement, setChargement] = useState(true);
  const [jours, setJours] = useState(30);

  const charger = useCallback(async (fenetre: number) => {
    setChargement(true);
    setErreur(null);
    try {
      setDonnees(await api.getMetrics(fenetre));
    } catch (caught) {
      setErreur(caught instanceof Error ? caught.message : "Indicateurs indisponibles.");
    } finally {
      setChargement(false);
    }
  }, []);

  useEffect(() => {
    void charger(jours);
  }, [charger, jours]);

  if (chargement && !donnees) {
    return <div className="view-pad panel-empty">Relevé des indicateurs…</div>;
  }
  if (erreur) {
    return (
      <div className="view-pad">
        <p className="login-error" role="alert">
          {erreur}
        </p>
      </div>
    );
  }
  if (!donnees) return null;

  const { corpus, stockages, latence, orchestrateur, graphe, securite, recherche, journal } =
    donnees;
  const verdict = stockages.verdict;
  const perimetre = stockages.perimetre_conversationnel;

  return (
    <div className="view-pad dashboard">
      {/* Les filtres en une ligne au-dessus des indicateurs. */}
      <div className="dashboard-head">
        <h2>
          <IconChart size={15} /> Indicateurs du système
        </h2>
        <div className="dashboard-controls">
          <label className="dashboard-window">
            Fenêtre
            <select
              className="select-pill"
              value={jours}
              onChange={(event) => setJours(Number(event.target.value))}
            >
              <option value={1}>24 heures</option>
              <option value={7}>7 jours</option>
              <option value={30}>30 jours</option>
              <option value={90}>90 jours</option>
            </select>
          </label>
          <button type="button" className="tool-toggle" onClick={() => void charger(jours)}>
            Actualiser
          </button>
        </div>
      </div>

      <p className="dashboard-lead">{donnees.lecture}</p>

      {/* ── Corpus ─────────────────────────────────────────────────────── */}
      <section className="dashboard-section">
        <h3>Corpus et provenance</h3>
        <div className="kpi-row">
          <Tuile titre="Documents indexés" indicateur={corpus.documents} />
          <Tuile titre="Passages" indicateur={corpus.passages} />
          <Tuile titre="Ingestions partielles" indicateur={corpus.documents_partiels} basMieux />
          <Jauge titre="Provenance établie" indicateur={corpus.provenance_etablie} />
          <Jauge titre="Pagination imprimée lue" indicateur={corpus.pagination_lue} />
        </div>
      </section>

      {/* ── Stockages : un tableau, qui ne cache aucune colonne ───────── */}
      <section className="dashboard-section">
        <h3>
          Concordance des stockages
          {verdict && (
            <span className={`etat-pastille ${verdict.conforme ? "ok" : "ko"}`}>
              {verdict.conforme ? "conforme" : "non conforme"}
            </span>
          )}
        </h3>
        {stockages.indisponible ? (
          <p className="panel-empty">{stockages.indisponible}</p>
        ) : (
          <>
            <table className="dashboard-table">
              <thead>
                <tr>
                  <th>Stockage</th>
                  <th>Source de vérité</th>
                  <th>Détenu</th>
                  <th>Manquants</th>
                  <th>Orphelins</th>
                </tr>
              </thead>
              <tbody>
                {(stockages.stockages ?? []).map((ligne) => (
                  <tr key={ligne.stockage}>
                    <td>{ligne.stockage}</td>
                    <td>{ligne.verite.toLocaleString("fr-FR")}</td>
                    <td>
                      {ligne.indisponible
                        ? "injoignable"
                        : ligne.stockage_effectif.toLocaleString("fr-FR")}
                    </td>
                    <td className={ligne.manquants ? "chiffre-alerte" : undefined}>
                      {ligne.manquants}
                    </td>
                    <td className={ligne.orphelins ? "chiffre-alerte" : undefined}>
                      {ligne.orphelins}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="dashboard-note">
              Des effectifs égaux ne prouvent rien : la comparaison porte sur les
              identifiants. Un <strong>manquant</strong> se réindexe, un{" "}
              <strong>orphelin</strong> se purge — les confondre fait choisir la
              mauvaise réparation.
              {perimetre && (
                <>
                  {" "}
                  Périmètre conversationnel :{" "}
                  {perimetre.etanche ? "étanche" : "FUITE"} (
                  {perimetre.chunks_de_conversation} passages de pièces jointes).
                </>
              )}
              {stockages.references_d_articles != null && (
                <>
                  {" "}
                  Collisions de libellés d'articles :{" "}
                  {stockages.references_d_articles.collisions}.
                </>
              )}
            </p>
          </>
        )}
      </section>

      {/* ── Latence telle qu'elle a été servie ────────────────────────── */}
      <section className="dashboard-section">
        <h3>Latence des requêtes servies</h3>
        <div className="kpi-row">
          <Tuile titre="Requêtes" indicateur={latence.requetes} />
          <Tuile titre="Médiane" indicateur={latence.p50_ms} basMieux />
          <Tuile titre="95ᵉ centile" indicateur={latence.p95_ms} basMieux />
          <Tuile titre="Maximum" indicateur={latence.max_ms} basMieux />
          <Tuile titre="Confiance moyenne" indicateur={latence.confiance_moyenne} />
        </div>
        <p className="dashboard-note">
          Mesurée sur les requêtes réellement servies, non sur un banc : c'est ce
          que les usagers ont attendu.
        </p>
      </section>

      {/* ── Orchestrateur ──────────────────────────────────────────────── */}
      <section className="dashboard-section">
        <h3>
          <IconPulse size={13} /> D'où vient le temps
        </h3>
        {orchestrateur.indisponible ? (
          <p className="panel-empty">{orchestrateur.indisponible}</p>
        ) : (
          <>
            <Etapes etapes={orchestrateur.etapes} total={orchestrateur.total_ms} />
            <p className="dashboard-note">
              {orchestrateur.total_ms != null && (
                <>Total attribué : {(orchestrateur.total_ms / 1000).toFixed(1)} s. </>
              )}
              {orchestrateur.non_attribue_ms != null && (
                <>
                  Non attribué :{" "}
                  {(Number(orchestrateur.non_attribue_ms) / 1000).toFixed(1)} s — le
                  temps que personne ne réclame, rendu visible plutôt que réparti.
                </>
              )}
            </p>
          </>
        )}
      </section>

      {/* ── Modèle, recherche, sûreté ──────────────────────────────────── */}
      <section className="dashboard-section">
        <h3>Recherche et sûreté</h3>
        <div className="kpi-row">
          <Tuile titre="MRR" indicateur={recherche.mrr} />
          <Tuile titre="nDCG@5" indicateur={recherche.ndcg_5} />
          <Jauge
            titre="Injections réussies"
            indicateur={securite.taux_attaques_reussies}
            basMieux
          />
          <Jauge titre="Refus indus" indicateur={securite.taux_refus_indus} basMieux />
          <Tuile titre="Événements d'audit" indicateur={journal.evenements} />
          <Tuile titre="Dont signalés" indicateur={journal.signales} />
        </div>
        {estMesure(securite.taux_attaques_reussies) && (
          <p className="dashboard-note">
            {String((securite.taux_attaques_reussies as Indicateur).source)}.{" "}
            Le taux d'attaques est une <strong>borne inférieure</strong> : il ne
            compte que celles ayant laissé leur marque dans la réponse. Il se lit
            avec le taux de refus indus — un système qui refuse tout n'enregistre
            aucune attaque.
          </p>
        )}
      </section>

      {/* ── Graphe ─────────────────────────────────────────────────────── */}
      <section className="dashboard-section">
        <h3>Graphe de connaissances</h3>
        {graphe.indisponible ? (
          <p className="panel-empty">{graphe.indisponible}</p>
        ) : (
          <div className="kpi-row">
            {(graphe.noeuds ?? []).map((noeud) => (
              <div className="kpi-tile" key={`n-${noeud.etiquette}`}>
                <span className="kpi-title">{noeud.etiquette}</span>
                <span className="kpi-value">{noeud.effectif.toLocaleString("fr-FR")}</span>
                <span className="kpi-note">nœuds</span>
              </div>
            ))}
            {(graphe.relations ?? []).map((relation) => (
              <div className="kpi-tile" key={`r-${relation.type}`}>
                <span className="kpi-title">{relation.type}</span>
                <span className="kpi-value">{relation.effectif.toLocaleString("fr-FR")}</span>
                <span className="kpi-note">relations</span>
              </div>
            ))}
          </div>
        )}
        <p className="dashboard-note">
          Le graphe apporte des relations, non des extraits : une mention n'établit
          pas une compétence, et ces effectifs ne sont pas un degré de confiance.
        </p>
      </section>

      <p className="dashboard-foot">
        Relevé le {new Date(donnees.genere_le).toLocaleString("fr-FR")} · fenêtre de{" "}
        {donnees.fenetre_jours} jours
      </p>
    </div>
  );
}
