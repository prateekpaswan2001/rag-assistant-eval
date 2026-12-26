# FastAPI Service Basics

## Endpoints

FastAPI builds HTTP APIs from Python functions with type hints. A health endpoint reports service status, document count, and chunk count for monitoring. An ask endpoint accepts a question and returns the answer, citations, evidence scores, and latency.

## Validation

Pydantic models validate request bodies in FastAPI, so a missing question field returns a clear 422 error instead of a crash. Validation at the boundary keeps bad input out of retrieval code. Response models also document the API contract for clients.

## Running the service

Uvicorn serves a FastAPI application in production, usually behind a reverse proxy. For local development, uvicorn with reload restarts the server on code changes. A standard library HTTP server can expose the same endpoints when FastAPI is not installed.
