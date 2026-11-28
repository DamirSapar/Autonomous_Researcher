import operator
from typing import TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from settings import settings

# ==========================================
# 1. СХЕМЫ СОСТОЯНИЯ И ВЫВОДА (SCHEMAS)
# ==========================================

class ResearchState(TypedDict):
    topic: str  # Главная тема исследования

    # operator.add позволяет параллельным нодам добавлять элементы в список без перезаписи
    subtasks: Annotated[list[str], operator.add]  # Список подвопросов от Planner Agent
    found_facts: Annotated[
        list[str], operator.add
    ]  # Собранные факты от Search Agent

    status: Literal["in_progress", "completed", "error"]
    decision: bool
    iteration_count: int  # Счетчик итераций (защита от бесконечного цикла)

    result: str  # Финальный Markdown-отчет от Writer Agent

class EvaluatorDecision(BaseModel):
    """Схема структурированного ответа ИИ-Оценщика."""
    is_sufficient: bool = Field(
        description="True, если данные отвечают на поставленные вопросы и достаточно деталей для итогового отчета. False, если данных или деталей недостаточно для итогового отчета."
    )
    feedback: str = Field(
        description="что нужно еще добавить в случае false"
    )

class SubTasksList(BaseModel):
    subtasks: list[str] = Field(description="Список из 3-4 поисковых запросов")

# ==========================================
# 2. ИНИЦИАЛИЗАЦИЯ МОДЕЛЕЙ И ПРОМПТЫ
# ==========================================

planner_agent=ChatOpenAI(
    model="gpt-4o-mini",
    api_key=settings.OPENAI_API_KEY,
    temperature=0.0
)

search_agent=ChatOpenAI(
    model="gpt-4o-mini",
    api_key=settings.OPENAI_API_KEY,
    temperature=0.0
)
search_tool = DuckDuckGoSearchRun()
search_agent_with_tools = search_agent.bind_tools([search_tool])

evaluator_agent=ChatOpenAI(
    model="gpt-4o-mini",
    api_key=settings.OPENAI_API_KEY,
    temperature=0.0
)

writer_agent=ChatOpenAI(
    model="gpt-4o-mini",
    api_key=settings.OPENAI_API_KEY,
    temperature=0.0
)

PLANNER_PROMPT = (
    """Ты — шеф-редактор и исследователь.
    Твоя задача — получить главную тему исследования и разбить ее на 3-4 четких, конкретных подвопроса для детального анализа.
    Ответ выдавай в виде списка строго сформулированных поисковых запросов без лишнего текста."""
    )

SEARCH_PROMPT = (
    """Ты — специалист по сбору данных в сети.
    Твоя задача — взять предоставленный вопрос, выполнить поиск через доступный инструмент (Search Tool), извлечь только проверенные факты, цифры и ключевую информацию.
    Выдай сжатую выжимку без «воды»."""
    )

EVALUATOR_PROMPT = (
    """Ты — аналитик и рецензент. Оцени собранные данные по подзадачам.
    Проверь:
    1. Отвечают ли данные на поставленные вопросы?
    2. Достаточно ли деталей для итогового отчета?
    Ответь строго в формате JSON: {"is_sufficient": true/false, "feedback": "что добавить в случае false"}."""
    )

WRITER_PROMPT = (
    """Ты — ведущий аналитик.
    На основе всех собранных поисковых данных сформируй структурированный, качественный итоговый отчет в формате Markdown.
    Используй заголовки, списки, выделение главного и сделай краткое резюме в конце."""
    )

# ==========================================
# 3. УЗЛЫ ГРАФА (NODES)
# ==========================================

def plan(state:ResearchState):
    structured_planner = planner_agent.with_structured_output(SubTasksList)
    response = structured_planner.invoke([SystemMessage(content=PLANNER_PROMPT),
                                          {"role": "user", "content": f"Тема исследования: {state['topic']}"}
                                          ])
    return {
        "subtasks": response.subtasks,
        "status": "in_progress",
        "iteration_count": state.get("iteration_count", 0)
    }

def search(state: ResearchState):
    new_facts = []

    for task in state["subtasks"]:
        try:
            # Выполняем поиск с защитой от сетевых ошибок
            search_result = search_tool.run(task)
        except Exception as e:
            print(f"⚠️ Ошибка веб-поиска для задачи '{task}': {e}")
            search_result = "Не удалось получить данные из сети (таймаут или блокировка IP)."

        # Суммаризация запускается в любом случае и аккуратно обработает fallback-текст
        summary = search_agent.invoke([
            SystemMessage(content=SEARCH_PROMPT),
            {"role": "user", "content": f"Запрос: {task}\nНайденные данные: {search_result}"}
        ])
        
        new_facts.append(f"### {task}\n{summary.content}")

    return {"found_facts": new_facts}

def evaluate(state:ResearchState):
    structured_evaluator = evaluator_agent.with_structured_output(EvaluatorDecision)
    facts_text = "\n\n".join(state.get("found_facts", []))

    decision: EvaluatorDecision = structured_evaluator.invoke([
        SystemMessage(content=EVALUATOR_PROMPT),
        {"role": "user", "content": f"Тема: {state['topic']}\nСобранные факты:\n{facts_text}"}
    ])

    current_iterations = state.get("iteration_count",0)+1

    return {
        "iteration_count": current_iterations,
        "status":"completed" if decision.is_sufficient or current_iterations>=2 else "in_progress"
    }

def write(state:ResearchState):
    facts_text = "\n\n".join(state.get("found_facts", []))
    report = writer_agent.invoke([
            SystemMessage(content=WRITER_PROMPT),
            {"role": "user", "content": f"Тема: {state['topic']}\nВсе факты:\n{facts_text}"}
        ])

    return {
        "result": report.content,
        "status": "completed"
    }

# ==========================================
# 4. СБОРКА ГРАФА И ИНИЦИАЛИЗАЦИЯ ЧЕКПОИНТЕРА
# ==========================================

def should_continue(state: ResearchState) -> Literal["write", "search"]:
    if state["status"] == "completed":
        return "write"
    return "search"

builder = StateGraph(ResearchState)

builder.add_node("planner", plan)
builder.add_node("search", search)
builder.add_node("evaluator", evaluate)
builder.add_node("writer", write)

builder.add_edge(START, "planner")
builder.add_edge("planner", "search")
builder.add_edge("search", "evaluator")

builder.add_conditional_edges("evaluator", should_continue, {
    "write": "writer",
    "search": "search"
})

builder.add_edge("writer", END)

# Функция для получения скомпилированного графа с чекпоинтером
async def get_compiled_graph(checkpointer):
    """
    Принимает проинициализированный чекпоинтер и возвращает собранный граф.
    """
    return builder.compile(checkpointer=checkpointer)