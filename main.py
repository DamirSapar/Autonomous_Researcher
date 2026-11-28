from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers.research import router as research_router

app = FastAPI(
    title="AI Autonomous Researcher API",
    description="Чистая архитектура с раздельными роутерами ",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(research_router)