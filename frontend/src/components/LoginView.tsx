/**
 * Écran de connexion. Action M01.
 *
 * Il n'y a pas d'inscription : les comptes sont ouverts par un administrateur,
 * et le premier naît hors ligne (`scripts/admin/create_account.py`). Un lien
 * « créer un compte » serait donc un cul-de-sac, et une route d'amorçage
 * ouverte « tant qu'aucun compte n'existe » resterait béante entre le
 * déploiement et la première création.
 *
 * Le message d'échec est le même quel que soit le motif — compte inconnu, mot
 * de passe faux, compte désactivé — parce que le serveur lui-même ne les
 * distingue pas : les séparer permettrait d'énumérer les comptes existants.
 */
import { useState } from "react";

import * as api from "../api";
import { setSession } from "../auth";

export function LoginView() {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (busy) return;
    setError(null);
    setBusy(true);
    try {
      const result = await api.login(username.trim(), password);
      setSession(result.access_token, result.account);
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Connexion impossible. Vérifiez que l'API est démarrée.",
      );
      // Le mot de passe est effacé, pas le nom : réessayer ne doit pas obliger
      // à tout retaper, et laisser le mot de passe dans le champ après un
      // échec l'expose à qui passe derrière.
      setPassword("");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login-shell">
      <form className="login-card" onSubmit={submit}>
        <h1>GOV-AI 2.0</h1>
        <p className="login-lead">
          Assistant juridique et administratif adossé au corpus normatif
          camerounais. L&apos;accès est nominatif.
        </p>

        <label className="login-field">
          <span>Nom d&apos;utilisateur</span>
          <input
            type="text"
            value={username}
            onChange={(event) => setUsername(event.target.value)}
            autoComplete="username"
            autoFocus
            required
          />
        </label>

        <label className="login-field">
          <span>Mot de passe</span>
          <input
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete="current-password"
            required
          />
        </label>

        {error && (
          <p className="login-error" role="alert">
            {error}
          </p>
        )}

        <button type="submit" className="login-submit" disabled={busy || !username || !password}>
          {busy ? "Connexion…" : "Se connecter"}
        </button>

        <p className="login-note">
          Les comptes sont ouverts par un administrateur de l&apos;installation.
        </p>
      </form>
    </div>
  );
}
