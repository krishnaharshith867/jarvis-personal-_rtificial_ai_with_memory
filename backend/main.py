from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="JARVIS OS",
    description="Personal AI Memory Operating System",
    version="0.1.0"
)

# This allows your React frontend to talk to this backend
# Without this, the browser blocks cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/")
def root():
    return {
        "status": "JARVIS is alive",
        "version": "0.1.0",
        "message": "Personal AI Memory OS is running"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}