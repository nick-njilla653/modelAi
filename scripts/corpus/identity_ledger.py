"""
GOV-AI 2.0 — Registre d'identité : mémoire du nom d'origine d'un document.

Associe à l'empreinte SHA-256 d'un fichier le **nom sous lequel il est arrivé**,
afin que le classement ne détruise pas l'information dont il se sert.

Registre d'actions : **D04** (versionner les textes et la provenance), et
correctif d'un défaut du classement lui-même.

## Le défaut que ce registre corrige

Le classement renomme chaque fichier sous une forme canonique
(`type-numéro-date-intitulé.pdf`). Cette forme est dérivée de l'identité
établie, donc **plus pauvre que le nom d'origine** : elle ne garde du numéro
que ce qui a été reconnu, et rien de ce qui ne l'a pas été.

Or le nom d'origine est souvent la meilleure preuve disponible. Les fichiers
des portails officiels portent des noms transcrits à la main —
« Decree No. 2022_170 of 23 May 2022 to ratify the amended Framework
Agreement… » — tandis que le numéro imprimé sur l'acte scanné ressort de l'OCR
en « 2 0 2 2 I 1 7 0 », illisible.

Rejouer l'inventaire sur une arborescence déjà classée faisait donc **perdre**
de l'information à chaque passage : sur un essai, 87 documents ont perdu leur
numéro et 123 leur date, parce que le nom qui les portait avait été remplacé
par un slug qui ne les portait plus. Le classement est documenté comme
rejouable ; il devait l'être sans se dégrader.

La clé est l'empreinte du contenu, non le chemin : elle survit au
renommage, au déplacement, et reconnaît deux copies du même fichier.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

LEDGER_FILENAME = "identity_ledger.json"


class IdentityLedger:
    """Registre sha256 → nom d'origine, persistant entre les inventaires."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, dict[str, Any]] = {}
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._entries = data.get("entries", {})
        except (OSError, json.JSONDecodeError):
            # Un registre illisible ne doit pas bloquer un inventaire : on
            # repart à vide, et les noms d'origine du passage courant sont
            # réenregistrés.
            self._entries = {}

    def original_filename(self, sha256: str) -> Optional[str]:
        entry = self._entries.get(sha256)
        return entry.get("original_filename") if entry else None

    def remember(self, sha256: str, filename: str) -> str:
        """
        Enregistre le nom d'origine s'il est inconnu, et renvoie celui retenu.

        Le premier nom vu est conservé définitivement : un nom ultérieur est
        soit le même, soit le slug produit par un classement précédent — et
        celui-là ne doit jamais remplacer l'original.
        """
        entry = self._entries.get(sha256)
        if entry and entry.get("original_filename"):
            return entry["original_filename"]

        self._entries[sha256] = {
            "original_filename": filename,
            "first_seen": datetime.now(timezone.utc).isoformat(),
        }
        self._dirty = True
        return filename

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "kind": "govai2.corpus.identity_ledger",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "count": len(self._entries),
                    "entries": self._entries,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self._dirty = False

    def __len__(self) -> int:
        return len(self._entries)


def build_from_journals(journal_dir: Path, ledger_path: Path) -> dict[str, Any]:
    """
    Reconstitue le registre depuis les journaux de classement déjà écrits.

    Les journaux consignent, pour chaque déplacement, le chemin source et
    l'empreinte du fichier. Le **plus ancien** journal porte donc le nom
    d'origine ; les suivants portent des slugs. On les lit donc dans l'ordre
    chronologique et on ne garde que la première mention de chaque empreinte.

    Permet de rattraper l'information d'un corpus déjà classé, sans quoi le
    registre démarrerait vide et les noms d'origine seraient perdus.
    """
    ledger = IdentityLedger(ledger_path)
    recovered = 0
    examined = 0

    for journal in sorted(journal_dir.glob("classement_*.json")):
        try:
            data = json.loads(journal.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for operation in data.get("operations", []):
            digest = operation.get("sha256")
            source = operation.get("source")
            if not digest or not source:
                continue
            examined += 1
            if ledger.original_filename(digest) is None:
                ledger.remember(digest, Path(source).name)
                recovered += 1

    ledger.save()
    return {
        "journaux_lus": len(list(journal_dir.glob("classement_*.json"))),
        "operations_examinees": examined,
        "noms_recuperes": recovered,
        "taille_registre": len(ledger),
        "chemin": str(ledger_path),
    }


def main() -> int:
    import argparse
    import sys

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Reconstitue le registre d'identité depuis les journaux de classement"
    )
    parser.add_argument("--journaux", default="metadata/corpus/journaux")
    parser.add_argument("--out", default=f"metadata/corpus/{LEDGER_FILENAME}")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    journal_dir = Path(args.journaux)
    if not journal_dir.is_absolute():
        journal_dir = root / journal_dir
    ledger_path = Path(args.out)
    if not ledger_path.is_absolute():
        ledger_path = root / ledger_path

    if not journal_dir.is_dir():
        print(f"ERREUR : dossier de journaux introuvable : {journal_dir}", file=sys.stderr)
        return 1

    result = build_from_journals(journal_dir, ledger_path)
    print("── Registre d'identité ──")
    for key, value in result.items():
        print(f"  {key:<24} {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
