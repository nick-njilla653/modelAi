import { StrictMode, useSyncExternalStore } from "react";
import { createRoot } from "react-dom/client";

import { App } from "./App";
import { getToken, subscribe } from "./auth";
import "./styles.css";

const container = document.getElementById("root");
if (!container) {
  throw new Error("Élément #root introuvable dans index.html");
}

/**
 * Monte l'application sous une clé liée à la session.
 *
 * Changer la clé détruit le composant et tout son état : React remonte une
 * instance neuve. C'est une garantie **structurelle** là où vider les champs
 * un à un est une liste qu'on finit par oublier d'allonger.
 *
 * Le défaut qu'elle ferme : la déconnexion rendait le jeton sans démonter
 * l'application — `if (!token) return <LoginView />` sort du rendu, il ne
 * détruit rien. Le compte suivant retrouvait donc à l'écran la conversation
 * du précédent, son identifiant de session compris, et pouvait la poursuivre.
 *
 * Le serveur refuse désormais cette poursuite (404, `session_guard`), mais
 * afficher la conversation d'autrui restait une fuite en soi : le texte était
 * déjà sous les yeux du mauvais lecteur.
 *
 * La clé couvre aussi l'expiration du jeton, qui vide la session depuis
 * `api.ts` sans passer par le bouton de déconnexion.
 */
function Racine() {
  const token = useSyncExternalStore(
    subscribe,
    () => getToken(),
    () => null,
  );
  return <App key={token ?? "deconnecte"} />;
}

createRoot(container).render(
  <StrictMode>
    <Racine />
  </StrictMode>,
);
