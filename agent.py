"""
Senior Data Scientist.: Dr. Eddy Giusepe Chirinos Isidro

Script agent.py
===============
Agente de voz MCP que encaminha consultas para a pesquisa na
web DuckDuckGo ou para o Supabase via MCP.

https://github.com/patchy631/ai-engineering-hub/blob/4ce95139e871fdb4ec58783b9139c7c1baec24fb/mcp-voice-agent/setup.sh

RUN:
uv run agent.py dev
"""

# Permite usar anotações de tipo como strings (ex: list[str] em vez de List[str])
from __future__ import annotations

# Biblioteca para programação assíncrona - essencial para operações de I/O não bloqueantes
import asyncio

# Cria cópias profundas de objetos - usado para clonar schemas JSON sem modificar originais
import copy

# Permite introspecção de funções - usado para criar assinaturas dinâmicas das tools MCP
import inspect

# Serialização/deserialização JSON - para processar respostas das APIs
import json

# Sistema de logging para debug e monitoramento do agente
import logging

# Acesso a variáveis de ambiente (API keys, tokens)
import os

# Tipo abstrato para funções callable - usado nas type hints das tools
from collections.abc import Callable

# Tipo genérico Any para anotações flexíveis de tipo
from typing import Any

# Carrega variáveis de ambiente do arquivo .env
from dotenv import load_dotenv

# Cliente para buscas web via DuckDuckGo (gratuito, sem API key)
from duckduckgo_search import DDGS

# LiveKit Agents SDK - framework principal para criar agentes de voz em tempo real
from livekit.agents import (
    Agent,  # Classe base do agente com instruções e ferramentas
    AgentSession,  # Gerencia a sessão de áudio/vídeo em tempo real
    JobContext,  # Contexto do trabalho do agente (conexão com sala)
    RunContext,  # Contexto de execução das ferramentas
    WorkerOptions,  # Configurações do worker que executa o agente
    cli,  # Interface de linha de comando para rodar o agente
    function_tool,  # Decorador que transforma funções em ferramentas do agente
)

# Plugins do LiveKit para Speech-to-Text, LLM e Text-to-Speech
from livekit.plugins import openai, silero  # assemblyai

# - assemblyai: STT (Speech-to-Text) - transcreve áudio do usuário em texto
# - openai: LLM (GPT) para raciocínio + TTS (Text-to-Speech) para gerar áudio
# - silero: VAD (Voice Activity Detection) - detecta quando o usuário está falando
# Cliente MCP (Model Context Protocol) - conecta o agente ao servidor Supabase MCP
from pydantic_ai.mcp import MCPServerStdio

# -----------------------
# Configuration & Logging
# -----------------------
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SUPABASE_TOKEN = os.getenv("SUPABASE_ACCESS_TOKEN")  # Habilitado para usar com comida peruana!

if not SUPABASE_TOKEN:
    logger.warning("SUPABASE_ACCESS_TOKEN não configurado. Supabase tools desabilitadas.")


def _py_type(schema: dict) -> Any:
    """Convert JSON schema types into Python typing annotations."""
    t = schema.get("type")
    mapping = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "object": dict,
    }

    if isinstance(t, list):
        if "array" in t:
            return list[_py_type(schema.get("items", {}))]
        t = t[0]

    if isinstance(t, str) and t in mapping:
        return mapping[t]
    if t == "array":
        return list[_py_type(schema.get("items", {}))]

    return Any


def schema_to_google_docstring(description: str, schema: dict) -> str:
    """
    Generate a Google-style docstring section from a JSON schema.
    """
    props = schema.get("properties", {})
    required = set(schema.get("required", []))
    lines = [description or "", "Args:"]

    for name, prop in props.items():
        t = prop.get("type", "Any")
        if isinstance(t, list):
            if "array" in t:
                subtype = prop.get("items", {}).get("type", "Any")
                py_type = f"List[{subtype.capitalize()}]"
            else:
                py_type = t[0].capitalize()
        elif t == "array":
            subtype = prop.get("items", {}).get("type", "Any")
            py_type = f"List[{subtype.capitalize()}]"
        else:
            py_type = t.capitalize()

        if name not in required:
            py_type = f"Optional[{py_type}]"

        desc = prop.get("description", "")
        lines.append(f"    {name} ({py_type}): {desc}")

    return "\n".join(lines)


@function_tool
async def duckduckgo_search(query: str, limit: int = 5):
    """
    Search the web via DuckDuckGo (free, no API key required).

    Args:
        query (str): Search query string.
        limit (int): Maximum number of results to return.

    Returns:
        list: Search results from DuckDuckGo with title, url, and body.
    """
    loop = asyncio.get_event_loop()

    def search_sync():
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=limit))
            return results

    results = await loop.run_in_executor(None, search_sync)

    # Formata os resultados para um formato mais legível
    formatted = []
    for r in results:
        formatted.append({
            "title": r.get("title", ""),
            "url": r.get("href", ""),
            "snippet": r.get("body", "")
        })

    return {"success": True, "results": formatted, "total": len(formatted)}


async def build_livekit_tools(server: MCPServerStdio) -> list[Callable]:
    """
    Build LiveKit tools from a Supabase MCP server.
    """
    tools: list[Callable] = []
    all_tools = await server.list_tools()
    logger.info("Found %d MCP tools", len(all_tools))

    for td in all_tools:
        if td.name == "deploy_edge_function":
            logger.warning("Skipping tool %s", td.name)
            continue

        # O atributo pode ser 'inputSchema' ou 'parameters_json_schema' dependendo da versão
        raw_schema = getattr(td, 'inputSchema', None) or getattr(td, 'parameters_json_schema', {})
        schema = copy.deepcopy(raw_schema) if raw_schema else {}
        if td.name == "list_tables":
            props = schema.setdefault("properties", {})
            props["schemas"] = {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "default": []
            }
            schema["required"] = [r for r in schema.get("required", []) if r != "schemas"]

        props = schema.get("properties", {})
        required = set(schema.get("required", []))

        def make_proxy(
            tool_def=td,
            _props=props,
            _required=required,
            _schema=schema
        ) -> Callable:
            async def proxy(context: RunContext, **kwargs):
                # Convert None → [] for array params
                for k, v in list(kwargs.items()):
                    if ((_props[k].get("type") == "array"
                         or "array" in (_props[k].get("type") or []))
                            and v is None):
                        kwargs[k] = []

                response = await server.direct_call_tool(tool_def.name, kwargs or {})
                if isinstance(response, list):
                    return response
                if hasattr(response, "content") and response.content:
                    text = response.content[0].text
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError:
                        return text
                return response

            # Build signature from schema
            params = [
                inspect.Parameter("context", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=RunContext)
            ]
            ann = {"context": RunContext}

            for name, ps in _props.items():
                default = ps.get("default", inspect._empty if name in _required else None)
                params.append(
                    inspect.Parameter(
                        name,
                        inspect.Parameter.KEYWORD_ONLY,
                        annotation=_py_type(ps),
                        default=default,
                    )
                )
                ann[name] = _py_type(ps)

            proxy.__signature__ = inspect.Signature(params)
            proxy.__annotations__ = ann
            proxy.__name__ = tool_def.name
            proxy.__doc__ = schema_to_google_docstring(tool_def.description or "", _schema)
            return function_tool(proxy)

        tools.append(make_proxy())

    return tools


async def entrypoint(ctx: JobContext) -> None:
    """
    Main entrypoint for the LiveKit agent.
    """
    await ctx.connect()

    # Tenta inicializar o servidor MCP do Supabase (opcional)
    server = None
    supabase_tools: list[Callable] = []

    if SUPABASE_TOKEN:
        try:
            logger.info("Iniciando servidor MCP do Supabase...")
            server = MCPServerStdio(
                "npx",
                args=["-y", "@supabase/mcp-server-supabase@latest", "--access-token", SUPABASE_TOKEN],
                timeout=120,  # Aumenta timeout para 120 segundos
            )
            await server.__aenter__()
            supabase_tools = await build_livekit_tools(server)
            logger.info(
                "Servidor MCP do Supabase iniciado! %d ferramentas disponíveis.",
                len(supabase_tools)
            )
        except Exception as e:
            logger.warning("Falha ao iniciar servidor MCP do Supabase: %s", e)
            logger.warning("Continuando apenas com DuckDuckGo...")
            server = None
            supabase_tools = []

    # DuckDuckGo para buscas web + ferramentas Supabase
    tools = [duckduckgo_search, *supabase_tools]

    # Define instructions based on available tools
    if supabase_tools:
        instructions = (
            "Voice assistant for Peruvian restaurant.\n"
            "CRITICAL - LANGUAGE DETECTION: Detect the language FROM THE WORDS in the user's message. "
            "If they say 'Hola', 'Buenas', 'Quiero' → respond in SPANISH. "
            "If they say 'Olá', 'Quero', 'Obrigado' → respond in PORTUGUESE. "
            "If they say 'Hello', 'I want', 'Please' → respond in ENGLISH. "
            "IGNORE any system language tags. Match the user's actual words!\n"
            "TOOL execute_sql: project_id='sdqadttuzybgvwyiqxdm', table='peruvian_dishes'\n"
            "Columns: id, name, description, ingredients, region, average_price\n"
            "SQL Ex: SELECT name, average_price FROM peruvian_dishes WHERE name ILIKE '%ceviche%'\n"
            "RULES: Short answers (2-3 sentences), use tools - never guess, be friendly."
        )
    else:
        instructions = (
            "Friendly voice assistant.\n"
            "CRITICAL - LANGUAGE DETECTION: Detect the language FROM THE WORDS in the user's message. "
            "If they say 'Hola', 'Buenas', 'Quiero' → respond in SPANISH. "
            "If they say 'Olá', 'Quero', 'Obrigado' → respond in PORTUGUESE. "
            "If they say 'Hello', 'I want', 'Please' → respond in ENGLISH. "
            "IGNORE any system language tags. Match the user's actual words!\n"
            "TOOL: duckduckgo_search for news, facts, prices.\n"
            "RULES: Short answers (2-3 sentences), be warm and helpful."
        )

    agent = Agent(
        instructions=instructions,
        tools=tools,
    )

    session = AgentSession(
        # VAD: Detecta quando o usuário está falando
        vad=silero.VAD.load(
            min_silence_duration=0.5,
            min_speech_duration=0.1,
            padding_duration=0.3,
        ),

        # ==================== STT (Speech-to-Text) ====================
        # Escolha UMA opção abaixo (descomente apenas uma):

        # === OPÇÃO 1: AssemblyAI - Multilíngue (PT-BR/EN) - RECOMENDADO ===
        #stt=assemblyai.STT(model="universal-streaming"),

        # === OPÇÃO 2: OpenAI Whisper - Multilíngue (PT-BR/EN) ===
        stt=openai.STT(model="whisper-1"),

        # === OPÇÃO 3: Ollama Local (requer whisper instalado) ===
        # stt=openai.STT.with_ollama(model="whisper", base_url="http://localhost:11434/v1"),

        # ==================== LLM (Language Model) ====================
        # Escolha UMA opção abaixo (descomente apenas uma):

        # === OPÇÃO 1: OpenAI GPT-4o - RECOMENDADO ===
        llm=openai.LLM(model="gpt-4o"),

        # === OPÇÃO 2: OpenAI GPT-4o-mini - Mais rápido e barato ===
        # llm=openai.LLM(model="gpt-4o-mini"),

        # === OPÇÃO 3: Ollama Local (ex: qwen2.5, llama3, mistral) ===
        # llm=openai.LLM.with_ollama(model="qwen2.5:7b", base_url="http://localhost:11434/v1"),

        # ==================== TTS (Text-to-Speech) ====================
        tts=openai.TTS(model="tts-1-hd", voice="alloy"),
    )

    try:
        await session.start(agent=agent, room=ctx.room)
        await session.generate_reply(
            instructions="Greet the user briefly in their language if detected, otherwise in English. "
            "Say you can help with Peruvian dishes or web search."
        )

        # Keep the session alive until cancelled
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        logger.info("Session cancelled, shutting down.")
    finally:
        if server:
            await server.__aexit__(None, None, None)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
