from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.exception import InvalidImageError, ModelNotReadyError, ServiceBusyError
from app.inference.manager import ModelManager

ERROR_STATUS = {InvalidImageError: 400, ModelNotReadyError: 503, ServiceBusyError: 503}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = ModelManager()
    app.state.models.start()
    yield
    app.state.models.stop()


def handle_error(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=ERROR_STATUS[type(error)])


app = FastAPI(title="PASCAL VOC object detection", lifespan=lifespan)
app.include_router(router)
for error_type in ERROR_STATUS:
    app.add_exception_handler(error_type, handle_error)
