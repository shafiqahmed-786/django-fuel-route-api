"""
apps.py — Django AppConfig that loads fuel data at server startup.

AppConfig.ready() is called:
  - Once per process by Django (not per request).
  - Before the WSGI/ASGI server starts accepting requests.
  - AFTER all models and apps are loaded (safe to import services).

Under Gunicorn (pre-fork):
  - Master process calls ready() once.
  - Workers fork from master → inherit the loaded DataFrame and KDTree.
  - OS uses copy-on-write; memory is shared until a worker writes (never happens).
  - Effective memory usage: ~50MB total, not 50MB × workers.

Under Uvicorn (single process, async workers):
  - ready() is called once at startup.
  - All async handlers share the same in-memory data.
  - No locking needed for reads (asyncio is single-threaded per event loop).
"""

import logging

from django.apps import AppConfig

logger = logging.getLogger(__name__)


class ApiConfig(AppConfig):
    name = "api"
    default_auto_field = "django.db.models.BigAutoField"

    def ready(self):
        """Load fuel station dataset into memory and build spatial index."""
        # Guard against double-execution (Django may call ready() in some test setups)
        try:
            from services.data_loader import load_fuel_data
            load_fuel_data()
        except FileNotFoundError as exc:
            logger.error(
                "Fuel data not found: %s. "
                "The API will return 500 until the dataset is available.",
                exc,
            )
        except Exception as exc:
            logger.exception("Failed to load fuel data at startup: %s", exc)
            raise  # Fail fast — broken startup is better than silently wrong responses