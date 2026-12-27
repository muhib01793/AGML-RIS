"""FastAPI application factory and ASGI entry point."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api.auth import router as auth_router
from backend.api.datasets import router as datasets_router
from backend.api.experiments import router as experiments_router
from backend.api.health import router as health_router
from backend.api.models import router as models_router
from backend.api.training import router as training_router
from backend.core.config import Settings, get_settings
from backend.core.exceptions import ApplicationError
from backend.core.logging import configure_logging, get_logger


def _error_payload(
    code: str,
    message: str,
    details: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details or {},
        }
    }


def _install_exception_handlers(application: FastAPI) -> None:
    logger = get_logger("api")

    @application.exception_handler(ApplicationError)
    async def application_error_handler(
        request: Request,
        error: ApplicationError,
    ) -> JSONResponse:
        if error.status_code >= 500:
            logger.error(
                "Application request failed",
                extra={
                    "path": request.url.path,
                    "method": request.method,
                    "error_code": error.code,
                    "status_code": error.status_code,
                },
            )
            message = "The service could not complete the request."
            details: dict[str, Any] = {}
        else:
            message = error.message
            details = error.details

        return JSONResponse(
            status_code=error.status_code,
            content=jsonable_encoder(
                _error_payload(error.code, message, details)
            ),
        )

    @application.exception_handler(RequestValidationError)
    async def request_validation_handler(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        del request
        details = [
            {
                "location": list(item.get("loc", ())),
                "message": item.get("msg", "Invalid value."),
                "type": item.get("type", "value_error"),
            }
            for item in error.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=jsonable_encoder(
                _error_payload(
                    "validation_error",
                    "Request validation failed.",
                    details,
                )
            ),
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request,
        error: StarletteHTTPException,
    ) -> JSONResponse:
        del request
        try:
            message = HTTPStatus(error.status_code).phrase
        except ValueError:
            message = "Request failed."
        return JSONResponse(
            status_code=error.status_code,
            content=_error_payload("http_error", message),
            headers=error.headers,
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request,
        error: Exception,
    ) -> JSONResponse:
        logger.error(
            "Unhandled API exception",
            extra={"path": request.url.path, "method": request.method},
            exc_info=(type(error), error, error.__traceback__),
        )
        return JSONResponse(
            status_code=500,
            content=_error_payload(
                "internal_error",
                "An unexpected error occurred.",
            ),
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured AGML-RIS API application."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger = configure_logging(app_settings.log_level)
        logger.info(
            "AGML-RIS API started",
            extra={
                "environment": app_settings.environment,
                "version": app_settings.app_version,
            },
        )
        try:
            yield
        finally:
            logger.info("AGML-RIS API stopped")

    application = FastAPI(
        title=app_settings.app_name,
        description=app_settings.app_description,
        version=app_settings.app_version,
        docs_url="/docs" if app_settings.debug else None,
        redoc_url="/redoc" if app_settings.debug else None,
        openapi_url="/openapi.json" if app_settings.debug else None,
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.include_router(
        health_router,
        prefix=app_settings.api_v1_prefix,
    )
    application.include_router(
        auth_router,
        prefix=app_settings.api_v1_prefix,
    )
    application.include_router(
        datasets_router,
        prefix=app_settings.api_v1_prefix,
    )
    application.include_router(
        training_router,
        prefix=app_settings.api_v1_prefix,
    )
    application.include_router(
        models_router,
        prefix=app_settings.api_v1_prefix,
    )
    application.include_router(
        experiments_router,
        prefix=app_settings.api_v1_prefix,
    )
    _install_exception_handlers(application)

    if app_settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=app_settings.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

    return application


app = create_app()
