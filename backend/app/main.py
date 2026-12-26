from fastapi import FastAPI

from app.api.auth import router as auth_router
from app.api.document import router as document_router
from app.api.qa import router as qa_router


app = FastAPI(
    title="RAG Knowledge Assistant",
    version="1.0.0",
)

app.include_router(auth_router)
app.include_router(document_router)
app.include_router(qa_router)


@app.get("/")
def root():

    return {
        "message": "Welcome to RAG Knowledge Assistant 🚀"
    }