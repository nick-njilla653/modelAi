from fastapi import APIRouter
from app.api.v1 import auth, health, query, ingest, evaluation, finetune, metrics, sessions

api_router = APIRouter()
# L'authentification est montée en premier : c'est la seule porte d'entrée
# ouverte sans jeton, et la lire d'abord dit où commence le cloisonnement.
api_router.include_router(auth.router)
api_router.include_router(health.router)
api_router.include_router(query.router)
api_router.include_router(ingest.router)
api_router.include_router(evaluation.router)
api_router.include_router(finetune.router)
api_router.include_router(sessions.router)
# Indicateurs pour le tableau de bord de l'administration.
api_router.include_router(metrics.router)

__all__ = ["api_router"]
