/**
 * Jeton d'accès et compte courant, côté interface.
 *
 * Action M01 du plan d'audit.
 *
 * ## Où le jeton est gardé
 *
 * Dans `localStorage`, afin qu'un rechargement de page ne déconnecte pas. Ce
 * n'est pas le choix le plus sûr — un script injecté dans la page y accède, ce
 * qu'un cookie `HttpOnly` interdirait — mais l'API est sans état et le même
 * jeton sert aux requêtes `fetch`, aux flux SSE et à la WebSocket, qu'un
 * cookie `HttpOnly` ne permettrait pas de lire pour les en-têtes. Le choix est
 * écrit ici pour qu'il soit révisé sciemment : passer aux cookies demande que
 * le serveur les pose et vérifie une protection CSRF, ce qui est un travail à
 * part entière.
 *
 * ## Ce que l'interface ne décide pas
 *
 * Les espaces accessibles viennent du serveur (`workspaces` dans
 * `/auth/me`), jamais d'une table de rôles recopiée ici. Deux tables
 * divergent toujours, et celle du client ne protège rien de toute façon : le
 * serveur refuse de son côté. Masquer une page est un confort d'ergonomie,
 * pas une mesure de sécurité.
 */
import type { AccountView, AppView, RedactionStyle } from "./types";

const TOKEN_KEY = "govai-token";

let token: string | null = readStoredToken();
let account: AccountView | null = null;

/** Prévenus à chaque changement d'état, pour que React se réaffiche. */
const listeners = new Set<() => void>();

function readStoredToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    // Navigation privée ou stockage bloqué : la session vaut pour l'onglet.
    return null;
  }
}

function notify(): void {
  listeners.forEach((listener) => listener());
}

export function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export const getToken = (): string | null => token;
export const getAccount = (): AccountView | null => account;
export const isAuthenticated = (): boolean => token !== null;

export function setSession(nextToken: string, nextAccount: AccountView): void {
  token = nextToken;
  account = nextAccount;
  try {
    localStorage.setItem(TOKEN_KEY, nextToken);
  } catch {
    /* sans persistance, la session reste valable pour cet onglet */
  }
  notify();
}

export function setAccount(nextAccount: AccountView): void {
  account = nextAccount;
  notify();
}

export function clearSession(): void {
  token = null;
  account = null;
  try {
    localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* rien à retirer */
  }
  notify();
}

/**
 * En-tête d'autorisation à joindre à une requête, s'il y a un jeton.
 *
 * Rend un objet vide plutôt que `{ Authorization: "Bearer null" }` : un en-tête
 * malformé ferait journaliser une tentative d'authentification invalide par le
 * serveur, là où il n'y a qu'une absence de connexion.
 */
export function authHeaders(): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/**
 * Appelé quand le serveur refuse pour défaut d'authentification.
 *
 * Un 401 ferme la session : le jeton est absent, invalide ou expiré, et le
 * garder ferait échouer toutes les requêtes suivantes sans que l'usager
 * comprenne pourquoi. Un 403 ne la ferme **pas** — le compte est bien
 * authentifié, il n'a simplement pas le rang, et déconnecter l'enverrait
 * s'identifier à nouveau pour rien.
 */
export function handleUnauthorized(): void {
  if (token !== null) clearSession();
}

/** Vrai si le compte courant peut atteindre cet espace, selon le serveur. */
export function canAccess(view: AppView): boolean {
  if (!account) return false;
  return account.workspaces.includes(view);
}

/** Style de rédaction enregistré pour ce compte, ou le style neutre. */
export function preferredStyle(): RedactionStyle {
  return account?.redaction_style ?? "citizen";
}
