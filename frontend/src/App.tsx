import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";

import * as api from "./api";
import {
  canAccess,
  clearSession,
  getAccount,
  getToken,
  setAccount,
  subscribe,
} from "./auth";
import { Composer } from "./components/Composer";
import { CorpusView } from "./components/CorpusView";
import { DashboardView } from "./components/DashboardView";
import { EvaluationView } from "./components/EvaluationView";
import { FineTuningView } from "./components/FineTuningView";
import { HealthView } from "./components/HealthView";
import { IngestDialog } from "./components/IngestDialog";
import { Message } from "./components/Message";
import { Sidebar } from "./components/Sidebar";
import { SourcePanel } from "./components/SourcePanel";
import { LoginView } from "./components/LoginView";
import { IconBook, IconSidebar } from "./icons";
import type {
  AppView,
  ChatMessage,
  SessionDocument,
  Citation,
  CorpusDocument,
  Language,
  SessionSummary,
  UserProfile,
} from "./types";

const SUGGESTIONS = [
  { kind: "Question ponctuelle", text: "Quelles sont les conditions de la garde à vue ?" },
  { kind: "Vue d'ensemble", text: "Donne-moi une vue d'ensemble du Code de procédure pénale" },
  { kind: "Question ponctuelle", text: "Quelles sont les conditions du flagrant délit ?" },
  { kind: "Vue d'ensemble", text: "Que contient le Code pénal ?" },
];

const newId = () =>
  globalThis.crypto?.randomUUID?.() ?? `id-${Date.now()}-${Math.random().toString(16).slice(2)}`;

/**
 * Instantané de la session, lu depuis le module `auth`.
 *
 * `useSyncExternalStore` plutôt qu'un état React : le jeton est aussi écrasé
 * par `api.ts` lorsqu'une requête reçoit un 401, en dehors de tout rendu. Un
 * état local ne s'en apercevrait pas, et l'interface resterait affichée alors
 * que plus aucun appel n'aboutit.
 */
function useSession() {
  return useSyncExternalStore(
    subscribe,
    () => getToken(),
    () => null,
  );
}

export function App() {
  const token = useSession();
  const account = getAccount();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [documents, setDocuments] = useState<CorpusDocument[]>([]);
  const [sessionId, setSessionId] = useState<string>(() => newId());
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  // Style de rédaction : préférence du compte si elle est connue, style neutre
  // sinon. Ce n'est pas un droit — tout compte peut choisir n'importe lequel.
  const [profile, setProfile] = useState<UserProfile>(
    () => getAccount()?.redaction_style ?? "citizen",
  );
  const [language, setLanguage] = useState<Language>("fr");
  const [webSearch, setWebSearch] = useState(false);

  const [busy, setBusy] = useState(false);
  const [panelMode, setPanelMode] = useState<"citation" | "corpus" | null>(null);
  const [selectedCitationId, setSelectedCitationId] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [ingestOpen, setIngestOpen] = useState(false);
  const [sessionDocs, setSessionDocs] = useState<SessionDocument[]>([]);
  const [view, setView] = useState<AppView>("chat");
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      const stored = localStorage.getItem("govai-theme");
      if (stored === "light" || stored === "dark") return stored;
    } catch {
      /* stockage indisponible (navigation privée) : on garde le défaut */
    }
    return "dark";
  });

  const abortRef = useRef<AbortController | null>(null);
  const threadRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("govai-theme", theme);
    } catch {
      /* sans persistance, le thème reste valable pour la session */
    }
  }, [theme]);

  const refreshSessions = useCallback(async () => {
    try {
      setSessions(await api.listSessions());
    } catch {
      // La liste des conversations est un confort : son échec ne doit pas
      // empêcher de poser une question.
    }
  }, []);

  // Le compte est relu au montage et à chaque reconnexion : `workspaces` et le
  // style préféré viennent du serveur, et un jeton retrouvé dans le stockage
  // local ne dit rien de ce que le compte peut atteindre aujourd'hui — son
  // rôle a pu changer depuis.
  useEffect(() => {
    if (!token) return;
    void api
      .whoami()
      .then((fresh) => {
        setAccount(fresh);
        setProfile(fresh.redaction_style);
      })
      .catch(() => {
        // Un 401 a déjà fermé la session dans `api.ts` ; tout autre échec est
        // réseau, et il vaut mieux laisser l'usager réessayer que le déconnecter.
      });
  }, [token]);

  useEffect(() => {
    if (!token) return;
    void refreshSessions();
    void api.listDocuments().then(setDocuments).catch(() => setDocuments([]));
  }, [refreshSessions, token]);

  // Si le rôle change et retire l'accès à la vue ouverte, on revient au chat
  // plutôt que de laisser une page dont tous les appels échouent en 403.
  useEffect(() => {
    if (account && !canAccess(view)) setView("chat");
  }, [account, view]);

  // Suit le bas du fil pendant la génération.
  useEffect(() => {
    const el = threadRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 220;
    if (nearBottom) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const lastCitations = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const message = messages[i];
      if (message?.role === "assistant" && message.citations?.length) return message.citations;
    }
    return [] as Citation[];
  }, [messages]);

  const startNewChat = () => {
    setView("chat");
    abortRef.current?.abort();
    setMessages([]);
    setSessionId(newId());
    setActiveSessionId(null);
    setSessionDocs([]);
    setSelectedCitationId(null);
    setPanelMode(null);
    setSidebarOpen(false);
  };

  const openSession = async (id: string) => {
    setView("chat");
    abortRef.current?.abort();
    setSidebarOpen(false);
    try {
      const detail = await api.getSession(id);
      const restored: ChatMessage[] = [];
      for (const turn of detail.turns) {
        restored.push({ id: `${turn.turn_id}-q`, role: "user", content: turn.query });
        restored.push({
          id: turn.turn_id,
          role: "assistant",
          content: turn.answer_truncated
            ? `${turn.answer}\n\n*(Réponse enregistrée avant la conservation intégrale : seul un aperçu est disponible.)*`
            : turn.answer,
          citations: turn.citations,
          safetyFlags: turn.safety_flags,
          intent: turn.intent,
          latencyMs: turn.latency_ms,
          modelUsed: turn.model_used,
        });
      }
      setMessages(restored);
      setSessionId(detail.session_id);
      setActiveSessionId(detail.session_id);
      void api.listSessionDocuments(detail.session_id).then(setSessionDocs).catch(() => setSessionDocs([]));
      if (detail.profile) setProfile(detail.profile as UserProfile);
      if (detail.language === "fr" || detail.language === "en") setLanguage(detail.language);
    } catch (error) {
      setMessages([
        {
          id: newId(),
          role: "assistant",
          content: "",
          error: error instanceof Error ? error.message : "Conversation illisible.",
        },
      ]);
    }
  };

  const removeSession = async (id: string) => {
    try {
      await api.deleteSession(id);
      if (id === activeSessionId) startNewChat();
      await refreshSessions();
    } catch {
      /* la conversation reste affichée : rien de destructeur n'a eu lieu */
    }
  };

  const send = async (text: string) => {
    const assistantId = newId();
    setMessages((prev) => [
      ...prev,
      { id: newId(), role: "user", content: text },
      { id: assistantId, role: "assistant", content: "", streaming: true },
    ]);
    setBusy(true);
    setSelectedCitationId(null);

    const controller = new AbortController();
    abortRef.current = controller;

    const patch = (changes: Partial<ChatMessage>) =>
      setMessages((prev) =>
        prev.map((message) =>
          message.id === assistantId ? { ...message, ...changes } : message,
        ),
      );

    let buffer = "";

    try {
      await api.askStream(
        {
          query: text,
          session_id: sessionId,
          language,
          profile,
          web_search: webSearch ? true : null,
          top_k: 5,
        },
        (event) => {
          if (event.type === "stage") {
            patch({ stage: event.label });
          } else if (event.type === "answer_status") {
            // Le serveur annonce que le texte qui suit est provisoire
            // (action G07). L'interface le marque, au lieu d'afficher les
            // tokens comme un résultat contrôlé.
            patch({ verified: false });
          } else if (event.type === "token") {
            buffer += event.v;
            patch({ content: buffer, stage: undefined });
          } else if (event.type === "done") {
            patch({
              content: event.answer || buffer,
              streaming: false,
              // `verified` n'est vrai que si les nœuds de contrôle ont
              // tourné. Un `done` sans le champ vient d'un serveur antérieur
              // à G07 : on ne lui prête pas une vérification qu'il n'atteste
              // pas.
              verified: event.verified === true,
              verificationError: event.verification_error ?? null,
              ttftMs: event.time_to_first_token_ms ?? null,
              citationReport: event.citation_report ?? null,
              citations: event.citations,
              webSources: event.web_sources ?? [],
              graphEvidence: event.graph_evidence ?? [],
              safetyFlags: event.safety_flags,
              warnings: event.warnings,
              intent: event.intent ?? null,
              latencyMs: event.latency_ms,
              modelUsed: event.model_used,
            });
            if (event.citations.length > 0) setPanelMode("citation");
          } else if (event.type === "error") {
            // Le texte déjà reçu est conservé et marqué partiel : aucun
            // `done` ne suivra, donc il restera non vérifié. L'effacer
            // perdrait un fragment parfois utile ; le présenter comme une
            // réponse serait mentir.
            patch({
              streaming: false,
              error: event.message,
              verified: false,
              partial: event.texte_partiel ?? buffer.length > 0,
            });
          }
        },
        controller.signal,
      );
    } catch (error) {
      if (controller.signal.aborted) {
        // Arrêt demandé : on garde le texte déjà reçu plutôt que de le perdre.
        patch({
          streaming: false,
          content: buffer ? `${buffer}\n\n*(Génération interrompue.)*` : "",
          error: buffer ? undefined : "Génération interrompue avant toute réponse.",
        });
      } else {
        patch({
          streaming: false,
          error:
            error instanceof Error
              ? error.message
              : "Le serveur n'a pas répondu. Vérifiez que l'API est démarrée.",
        });
      }
    } finally {
      setBusy(false);
      abortRef.current = null;
      setActiveSessionId(sessionId);
      void refreshSessions();
    }
  };

  const stop = () => abortRef.current?.abort();

  const selectCitation = (citation: Citation) => {
    setSelectedCitationId(citation.chunk_id);
    setPanelMode("citation");
    requestAnimationFrame(() => {
      document
        .getElementById(`source-${citation.chunk_id}`)
        ?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  };

  // Porte d'authentification (action M01). Sans jeton, l'interface ne monte
  // même pas : tous les appels échoueraient en 401, et une coquille vide
  // laisserait croire à une panne.
  if (!token) return <LoginView />;

  const shellClass = [
    "shell",
    panelMode ? "panel-open" : "",
    sidebarOpen ? "sidebar-mobile-open" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className={shellClass}>
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        onNewChat={startNewChat}
        onSelectSession={openSession}
        onDeleteSession={removeSession}
        onOpenCorpus={() => setPanelMode("corpus")}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        corpusCount={documents.length}
        view={view}
        onViewChange={(next) => {
          // Garde côté interface en plus de celle du serveur : une entrée
          // masquée peut encore être atteinte par un état resté en mémoire.
          if (!canAccess(next)) return;
          setView(next);
          setSidebarOpen(false);
        }}
        account={account}
        onSignOut={() => {
          abortRef.current?.abort();
          // Tout l'etat de conversation est vide avant de rendre le jeton.
          //
          // Il ne l'etait pas, et c'est ce qui rendait la fuite visible : le
          // composant n'est pas demonte a la deconnexion — `if (!token)
          // return <LoginView />` sort du rendu sans detruire l'etat — si bien
          // que le compte suivant retrouvait a l'ecran la conversation du
          // precedent, son identifiant de session compris, et pouvait la
          // poursuivre. Le serveur refuse maintenant cette poursuite (404),
          // mais afficher la conversation d'autrui restait une fuite en soi.
          setMessages([]);
          setSessions([]);
          setSessionDocs([]);
          setSessionId(newId());
          setActiveSessionId(null);
          setSelectedCitationId(null);
          setPanelMode(null);
          setIngestOpen(false);
          setView("chat");
          setProfile("citizen");
          clearSession();
        }}
      />

      {sidebarOpen && (
        <button
          type="button"
          className="scrim"
          aria-label="Fermer le menu"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <main className="main">
        <div className="topbar">
          <button
            type="button"
            className="icon-button"
            onClick={() => setSidebarOpen((open) => !open)}
            aria-label="Afficher les conversations"
          >
            <IconSidebar />
          </button>
          <span className="topbar-title">
            {view === "dashboard"
              ? "Indicateurs du système"
              : view === "corpus"
              ? "Corpus documentaire"
              : view === "health"
              ? "Santé des services"
              : view === "evaluation"
                ? "Évaluation"
                : view === "finetuning"
                  ? "Fine-tuning"
                  : messages.length === 0
                    ? "Nouvelle conversation"
                    : messages[0]?.content}
          </span>
          <button
            type="button"
            className="icon-button"
            onClick={() => setPanelMode(panelMode === "corpus" ? null : "corpus")}
            aria-label="Documents du corpus"
          >
            <IconBook size={17} />
          </button>
        </div>

        {view === "dashboard" && canAccess("dashboard") && <DashboardView />}
        {view === "health" && canAccess("health") && <HealthView />}
        {view === "corpus" && canAccess("corpus") && <CorpusView />}
        {view === "evaluation" && canAccess("evaluation") && <EvaluationView />}
        {view === "finetuning" && canAccess("finetuning") && <FineTuningView />}

        {view === "chat" && sessionDocs.length > 0 && (
          <div className="attachments">
            <span className="attachments-label">
              Document{sessionDocs.length > 1 ? "s" : ""} joint
              {sessionDocs.length > 1 ? "s" : ""} à cette conversation
            </span>
            {sessionDocs.map((doc) => (
              <span key={doc.document_id} className="attachment">
                <span className="attachment-name">{doc.source}</span>
                <span className="attachment-meta">{doc.chunk_count} passages</span>
                <button
                  type="button"
                  className="attachment-remove"
                  aria-label={`Détacher « ${doc.source} »`}
                  onClick={() => {
                    void api
                      .detachSessionDocument(sessionId, doc.document_id)
                      .then(() =>
                        setSessionDocs((docs) =>
                          docs.filter((d) => d.document_id !== doc.document_id),
                        ),
                      )
                      .catch(() => undefined);
                  }}
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        )}

        {view === "chat" && (
        <div className="thread" ref={threadRef}>
          {messages.length === 0 ? (
            <div className="welcome">
              <h1>Que pouvons-nous chercher dans les textes ?</h1>
              <p>
                Chaque réponse cite le texte source dont elle est tirée. Le corpus
                contient actuellement{" "}
                {documents.length > 0
                  ? documents.map((d) => d.source).join(" et ")
                  : "aucun document"}
                .
              </p>
              <div className="suggestions">
                {SUGGESTIONS.map((suggestion) => (
                  <button
                    key={suggestion.text}
                    type="button"
                    className="suggestion"
                    onClick={() => void send(suggestion.text)}
                  >
                    <span className="suggestion-kind">{suggestion.kind}</span>
                    {suggestion.text}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="thread-inner">
              {messages.map((message) => (
                <Message
                  key={message.id}
                  message={message}
                  selectedCitationId={selectedCitationId}
                  onSelectCitation={selectCitation}
                />
              ))}
            </div>
          )}
        </div>
        )}

        {view === "chat" && (
        <Composer
          onSend={(text) => void send(text)}
          onStop={stop}
          busy={busy}
          profile={profile}
          onProfileChange={(next) => {
            // Appliqué tout de suite, enregistré ensuite : la question
            // suivante doit employer le style choisi sans attendre un
            // aller-retour, et l'enregistrement n'est qu'un confort pour la
            // prochaine ouverture.
            setProfile(next);
            void api
              .saveRedactionStyle(next)
              .then(setAccount)
              .catch(() => undefined);
          }}
          language={language}
          onLanguageChange={setLanguage}
          webSearch={webSearch}
          onWebSearchChange={setWebSearch}
          onOpenCorpus={() => setPanelMode("corpus")}
          onOpenIngest={() => setIngestOpen(true)}
        />
        )}
      </main>

      {ingestOpen && (
        <IngestDialog
          scope="conversation"
          sessionId={sessionId}
          onClose={() => setIngestOpen(false)}
          onIngested={() => {
            // La pièce jointe n'entre pas au corpus : rien à rafraîchir côté
            // corpus, on recharge la liste des documents de la conversation.
            void api
              .listSessionDocuments(sessionId)
              .then(setSessionDocs)
              .catch(() => undefined);
          }}
        />
      )}

      {panelMode && (
        <SourcePanel
          mode={panelMode}
          citations={lastCitations}
          selectedCitationId={selectedCitationId}
          documents={documents}
          onClose={() => setPanelMode(null)}
        />
      )}
    </div>
  );
}
