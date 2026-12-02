"""Application factory DragonCare backend."""

from __future__ import annotations

import logging

from flask import Flask

from .config import Config
from .routes.prediction import api
from .services.model_service import ModelService


def create_app(config_object=Config) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_object)

    logging.basicConfig(
        level=logging.DEBUG if app.config.get("DEBUG") else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Model dimuat sekali saat startup, bukan per request.
    service = ModelService(config_object)
    service.load_all()
    app.extensions["model_service"] = service

    app.register_blueprint(api)

    return app
