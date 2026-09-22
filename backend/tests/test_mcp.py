"""MCP Server 工具注册测试（不依赖真实 DB / LLM）"""
import pytest

from app.mcp_server import mcp


@pytest.mark.asyncio
async def test_mcp_tools_registered():
    """MCP Server 必须注册四个核心工具（外部 Agent 可发现）。"""
    tools = await mcp.list_tools()
    names = [t.name for t in tools]
    assert "hybrid_search" in names
    assert "agentic_search" in names
    assert "generate_report" in names
    assert "knowledge_base_stats" in names


@pytest.mark.asyncio
async def test_mcp_tool_descriptions_nonempty():
    """工具描述不能为空（描述是模型要读的文本，必须写清楚用途）。"""
    tools = await mcp.list_tools()
    for t in tools:
        assert t.description and len(t.description) > 10
