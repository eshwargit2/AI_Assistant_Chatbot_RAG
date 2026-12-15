from fastapi import FastAPI

app = FastAPI(title="Simple API")


@app.get("/")
def read_root() -> dict[str, str]:
    return {"message": "Hello from FastAPI"}


@app.get("/health")
def read_health() -> dict[str, str]:
    return {"status": "ok"}