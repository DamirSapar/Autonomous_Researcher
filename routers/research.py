import traceback
import uuid
import asyncio
from typing import Optional, Literal
from fastapi import APIRouter, HTTPException, status, BackgroundTasks
from pydantic import BaseModel, Field
from agents.research_agents import get_compiled_graph
from supabase import create_client, Client
from langchain_openai import OpenAIEmbeddings
from settings import settings

# Инициализация клиента Supabase
supabase: Client = create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small", api_key=settings.OPENAI_API_KEY)

# ==========================================
# 1. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ БАЗЫ ДАННЫХ
# ==========================================

async def save_task_to_db(task_id: str, topic: str, status: str, result: str = "", iteration_count: int = 0):
    """Асинхронное сохранение/обновление статуса задачи в Supabase."""
    data = {
        "id": task_id,
        "topic": topic,
        "status": status,
        "result": result,
        "iteration_count": iteration_count
    }
    await asyncio.to_thread(lambda: supabase.table("research_tasks").upsert(data).execute())

async def save_embeddings(task_id: str, report_text: str):
    """Генерация и сохранение эмбеддингов в pgvector."""
    if not report_text:
        return
    
    chunks = [c.strip() for c in report_text.split("\n\n") if c.strip()]
    vectors = await embeddings_model.aembed_documents(chunks)  # Асинхронный вызов OpenAI
    
    records = [
        {
            "task_id": task_id,
            "content": chunk,
            "embedding": vector
        }
        for chunk, vector in zip(chunks, vectors)
    ]
    
    if records:
        await asyncio.to_thread(lambda: supabase.table("research_embeddings").insert(records).execute())

async def get_task_from_db(task_id: str) -> dict:
    """Получение данных задачи из Supabase."""
    response = await asyncio.to_thread(
        lambda: supabase.table("research_tasks").select("*").eq("id", task_id).execute()
    )
    if not response.data:
        raise HTTPException(status_code=404, detail="Задача с таким ID не найдена")
    return response.data[0]

# ==========================================
# 2. SCHEMAS
# ==========================================

class ResearchRequest(BaseModel):
    topic: str = Field(..., description="Тема для исследования")

class ResearchStartResponse(BaseModel):
    task_id: str
    message: str

class ResearchStatusResponse(BaseModel):
    task_id: str
    status: Literal["in_progress", "completed", "error"]
    iteration_count: int

class ResearchResultResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[str] = None

# ==========================================
# 3. BACKGROUND TASK
# ==========================================

from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

async def run_research_graph(task_id: str, topic: str):
    connection_kwargs = {
        "autocommit": True,
        "prepare_threshold": None,
    }

    try:
        await save_task_to_db(task_id, topic, status="in_progress")
        
        initial_state = {
            "topic": topic,
            "subtasks": [],
            "found_facts": [],
            "status": "in_progress",
            "decision": False,
            "iteration_count": 0,
            "result": ""
        }
        
        config = {"configurable": {"thread_id": task_id}}

        # Явно открываем пул, создаем чекпоинтер и выполняем граф в одном блоке
        async with AsyncConnectionPool(
            conninfo=settings.SUPABASE_POSTGRES_URL,
            max_size=10,
            kwargs=connection_kwargs
        ) as pool:
            
            checkpointer = AsyncPostgresSaver(pool)
            await checkpointer.setup()
            
            compiled_graph = await get_compiled_graph(checkpointer)
            
            # Выполняем граф ПОКА пул активен
            final_state = await compiled_graph.ainvoke(initial_state, config=config)
        
        result_text = final_state.get("result", "")
        final_status = final_state.get("status", "completed")
        iterations = final_state.get("iteration_count", 0)
        
        await save_task_to_db(
            task_id, topic, status=final_status, result=result_text, iteration_count=iterations
        )
        
        if final_status == "completed":
            await save_embeddings(task_id, result_text)
            
    except Exception as e:
        print(f"❌ Ошибка в таске {task_id}: {e}")
        traceback.print_exc()
        await save_task_to_db(task_id, topic, status="error", result=str(e))
        
# ==========================================
# 4. ROUTER & ENDPOINTS
# ==========================================

router = APIRouter(prefix="/api/v1/research", tags=["Research"])

@router.post("/start", response_model=ResearchStartResponse, status_code=status.HTTP_202_ACCEPTED)
async def start_research(request: ResearchRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    
    # Регистрируем задачу сразу в Supabase
    await save_task_to_db(task_id, request.topic, status="in_progress")
    background_tasks.add_task(run_research_graph, task_id, request.topic)

    return ResearchStartResponse(
        task_id=task_id,
        message="Исследование успешно запущено в фоновом режиме."
    )

@router.get("/status/{task_id}", response_model=ResearchStatusResponse)
async def get_status(task_id: str):
    task_info = await get_task_from_db(task_id)
    return ResearchStatusResponse(
        task_id=task_info["id"],
        status=task_info["status"],
        iteration_count=task_info["iteration_count"]
    )

@router.get("/result/{task_id}", response_model=ResearchResultResponse)
async def get_result(task_id: str):
    task_info = await get_task_from_db(task_id)

    if task_info["status"] == "in_progress":
        return ResearchResultResponse(
            task_id=task_info["id"],
            status="in_progress",
            result="Отчет еще готовится. Проверьте позже."
        )

    return ResearchResultResponse(
        task_id=task_info["id"],
        status=task_info["status"],
        result=task_info["result"]
    )