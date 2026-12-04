"""
GOV-AI 2.0 — Service de reranking cross-encoder.
Implémente l'étape [RERANKING] de l'Algorithme 2.

Score final (Équation 4.2 du mémoire) :
  s_final(q, c_i) = s_rerank(q, c_i) + β · w_meta(c_i)

Modèle : Qwen3-Reranker ou BAAI/bge-reranker-v2-m3 (déployé localement).
"""
from __future__ import annotations

import asyncio
from typing import Any, Optional

from app.core.config import get_settings
from app.core.instrumentation import set_attributes, stage
from app.core.logging import get_logger

logger = get_logger(__name__)


class RerankingService:
    """
    Cross-encoder multilingue FR/EN pour le reranking.
    Pondération additionnelle par les métadonnées (pertinence documentaire).
    """

    #: Longueur maximale des paires (requête, passage) vues par le
    #: cross-encoder. Exposée comme attribut de classe parce que c'est le
    #: paramètre que l'essai E1 fait varier (512 puis 256), et qu'il doit
    #: apparaître dans la trace pour que la mesure soit interprétable.
    MAX_LENGTH = 512

    def __init__(self) -> None:
        self.settings = get_settings()
        self._model: Any = None
        #: Pourquoi le modèle est absent, le cas échéant. Sans cela, le repli
        #: RRF est indiscernable d'un reranking réussi dans les résultats :
        #: c'est ce qui permettait de publier une mesure « B3 » obtenue sans
        #: cross-encoder.
        self._load_failure: Optional[str] = None
        self._load_duration_ms: Optional[float] = None

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_failure(self) -> Optional[str]:
        return self._load_failure

    async def _ensure_model_loaded(self) -> None:
        """Chargement lazy du cross-encoder (timeout 45 s — fallback RRF si lent)."""
        if self._model is not None:
            return

        with stage("rerank.model_load", modele=self.settings.reranker_model,
                   device=self.settings.reranker_device) as measured:
            try:
                from sentence_transformers import CrossEncoder

                loop = asyncio.get_event_loop()
                self._model = await asyncio.wait_for(
                    loop.run_in_executor(
                        None,
                        lambda: CrossEncoder(
                            self.settings.reranker_model,
                            device=self.settings.reranker_device,
                            max_length=self.MAX_LENGTH,
                        ),
                    ),
                    timeout=45.0,
                )
                self._load_failure = None
                measured["charge"] = True
                logger.info("reranker_model_loaded", model=self.settings.reranker_model)
            except asyncio.TimeoutError:
                self._load_failure = "délai de chargement dépassé (45 s)"
                measured["charge"] = False
                logger.warning(
                    "reranker_load_timeout",
                    model=self.settings.reranker_model,
                    fallback="rrf_score",
                )
            except ImportError:
                self._load_failure = "sentence-transformers absent"
                measured["charge"] = False
                logger.warning(
                    "reranker_model_unavailable",
                    model=self.settings.reranker_model,
                    fallback="rrf_score",
                )
            except Exception as exc:
                self._load_failure = f"{type(exc).__name__}: {exc}"
                measured["charge"] = False
                logger.error("reranker_load_failed", error=str(exc))

    async def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Reranke les chunks candidats via cross-encoder.

        Équation 4.2 :
          s_final = α · s_rerank + β · w_meta
          α = reranker_weight_score (0.85)
          β = reranker_weight_meta  (0.15)

        Args:
            query: Requête de l'utilisateur
            chunks: Chunks candidats (sortie RRF)
            top_k: Nombre final de résultats

        Returns:
            Chunks reranked avec rerank_score et final_score
        """
        if not chunks:
            return []

        await self._ensure_model_loaded()

        if self._model is None:
            # Fallback : utiliser le score RRF. Signalé dans la trace, car un
            # classement RRF présenté comme reclassé est un résultat faux.
            set_attributes(
                reranker_applique=False,
                reranker_repli="rrf",
                reranker_raison=self._load_failure or "modèle non chargé",
            )
            for chunk in chunks:
                chunk["rerank_score"] = chunk.get("rrf_score", 0.0)
                chunk["final_score"] = chunk.get("rrf_score", 0.0)
                chunk["rerank_applied"] = False
            return sorted(chunks, key=lambda c: c.get("final_score", 0.0), reverse=True)[:top_k]

        try:
            result = await self._rerank_with_cross_encoder(query, chunks, top_k)
            set_attributes(
                reranker_applique=True,
                reranker_modele=self.settings.reranker_model,
                reranker_device=self.settings.reranker_device,
                reranker_max_length=self.MAX_LENGTH,
                reranker_candidats=len(chunks),
            )
            return result
        except Exception as exc:
            logger.error("reranking_failed", error=str(exc))
            set_attributes(
                reranker_applique=False,
                reranker_repli="rrf",
                reranker_raison=f"{type(exc).__name__}: {exc}",
            )
            # Fallback sur RRF
            for chunk in chunks:
                chunk["final_score"] = chunk.get("rrf_score", 0.0)
                chunk["rerank_applied"] = False
            return sorted(chunks, key=lambda c: c["final_score"], reverse=True)[:top_k]

    async def _rerank_with_cross_encoder(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Reranking effectif avec cross-encoder."""
        loop = asyncio.get_event_loop()

        # Préparer les paires (query, passage)
        pairs = [(query, chunk.get("content", "")) for chunk in chunks]

        # Prédiction en executor (bloquant). Chronométrée à part du chargement
        # du modèle : l'un est un coût unique, l'autre est payé à chaque
        # requête, et l'objectif de réduction de 50 % porte sur le second.
        with stage(
            "rerank.predict",
            paires=len(pairs),
            max_length=self.MAX_LENGTH,
            caracteres_total=sum(len(passage) for _, passage in pairs),
        ):
            scores = await loop.run_in_executor(
                None,
                lambda: self._model.predict(pairs, show_progress_bar=False).tolist(),
            )

        α = self.settings.reranker_weight_score
        β = self.settings.reranker_weight_meta

        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)
            w_meta = self._compute_metadata_weight(chunk)
            chunk["meta_weight"] = w_meta
            chunk["final_score"] = α * float(score) + β * w_meta
            chunk["rerank_applied"] = True

        # Trier par score final décroissant
        reranked = sorted(chunks, key=lambda c: c.get("final_score", 0.0), reverse=True)
        return reranked[:top_k]

    def _compute_metadata_weight(self, chunk: dict[str, Any]) -> float:
        """
        Calcule le poids des métadonnées (w_meta).
        Favorise les textes officiels (Constitution, lois) et les documents récents.
        Normalisation sur [0, 1].
        """
        weight = 0.5  # Base

        doc_type = chunk.get("doc_type", "").lower()
        institution = chunk.get("institution", "").lower()

        # Boost par type documentaire (hiérarchie normative camerounaise)
        type_weights = {
            "constitution": 1.0,
            "loi_organique": 0.9,
            "loi": 0.8,
            "ordonnance": 0.75,
            "decret": 0.7,
            "arrete": 0.65,
            "circulaire": 0.6,
            "acte_ohada": 0.75,
        }
        weight = max(weight, type_weights.get(doc_type, 0.5))

        # Boost institutions officielles
        if any(inst in institution for inst in ["presidence", "primature", "assemblee"]):
            weight = min(weight + 0.1, 1.0)

        return weight

    async def health_check(self) -> bool:
        """Vérifie que le reranker est opérationnel."""
        try:
            await self._ensure_model_loaded()
            return self._model is not None
        except Exception:
            return False
