"""F20：引用定位信息（页码 / 片段序号 / 文档 id）+ 被引原文可核对。

修复前的问题：
  1. ``Citation`` / ``CitationItem`` 只有 chunk_id / document_title / section /
     content_snippet（前 100 字），用户看到「《产品手册》· 3.2 安装」却不知道
     出自第几页、文档第几段，也无法核对被引原文；
  2. ``RetrievalResult`` 不带 ``Chunk.chunk_index``，``enforce_citations``
     规范化时把 metadata 里的 page_num 也丢了；
  3. 前端引用卡片只有 title + section + 100 字摘要，没有任何展开原文的入口。

本文件覆盖：enforce_citations 补齐 → 同步 / 流式 / 报告 / 单轮 / graph 输出 /
MCP 文本 全链路一致；旧构造方式与旧前端历史的兼容；前端只用 textContent。
"""
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.agents.types import Citation, CriticVerdict, SubQuery
from app.utils.citation import enforce_citations

BACKEND_DIR = Path(__file__).resolve().parents[1]


# ── 共用替身 ──────────────────────────────────────────────


def _chunk(**overrides) -> dict:
    """一个带完整定位信息的 chunk（PDF 第 9 页、文档第 5 段、document_id=42）。"""
    base = {
        "chunk_id": 7,
        "content": "安 装 说 明" * 40,  # 280 字：> 100（摘要截断）且 < 2000
        "document_id": 42,
        "document_title": "产品手册",
        "chunk_index": 5,
        "metadata": {"section": "3.2 安装", "page_num": 9},
        "scores": {"final": 0.9},
    }
    base.update(overrides)
    return base


def _mock_llm(content: str):
    response = MagicMock()
    response.content = content
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=response)
    return llm


class _StreamChunk:
    def __init__(self, content):
        self.content = content


def _stream_llm(tokens: list[str]):
    async def _astream(_messages):
        for token in tokens:
            yield _StreamChunk(token)

    llm = MagicMock()
    llm.astream = _astream
    return llm


def _assert_location(citation) -> None:
    """断言一条引用带齐定位信息与被引原文（同步/流式/报告共用）。"""
    assert citation.page_num == 9
    assert citation.chunk_index == 5
    assert citation.document_id == 42
    assert len(citation.content_snippet) == 100
    assert citation.chunk_content.startswith("安 装 说 明")
    assert len(citation.chunk_content) == 280
    assert len(citation.chunk_content) > len(citation.content_snippet)


# ── 1. enforce_citations：字段从 source chunk 权威值补齐 ──────


class TestEnforceCitationsLocation:
    def test_location_and_original_text_are_filled_from_source_chunk(self):
        answer, citations, valid = enforce_citations("安装见[1]。", [], [_chunk()])

        assert valid is True
        assert answer == "安装见[1]。"
        assert len(citations) == 1
        cit = citations[0]
        assert cit["page_num"] == 9
        assert cit["chunk_index"] == 5
        assert cit["document_id"] == 42
        # 摘要仍是 100 字语义，原文单独给且远长于摘要
        assert len(cit["content_snippet"]) == 100
        assert len(cit["chunk_content"]) == 280

    def test_chunk_content_is_capped_at_limit(self):
        # 运行时导入：修复前该常量不存在，失败信息更直白（而不是整文件 collection error）
        from app.utils.citation import CITATION_CHUNK_CONTENT_LIMIT

        long_text = "x" * (CITATION_CHUNK_CONTENT_LIMIT + 500)
        _, citations, _ = enforce_citations("[1]", [], [_chunk(content=long_text)])

        assert len(citations[0]["chunk_content"]) == CITATION_CHUNK_CONTENT_LIMIT
        assert len(citations[0]["content_snippet"]) == 100

    def test_missing_page_num_is_none(self):
        chunk = _chunk(metadata={"section": "前言"})
        _, citations, _ = enforce_citations("[1]", [], [chunk])

        assert citations[0]["page_num"] is None

    @pytest.mark.parametrize("bad_page", ["abc", "", None, True, [], {"x": 1}])
    def test_invalid_page_num_is_none(self, bad_page):
        chunk = _chunk(metadata={"page_num": bad_page})
        _, citations, _ = enforce_citations("[1]", [], [chunk])

        assert citations[0]["page_num"] is None

    @pytest.mark.parametrize("bad_int", ["abc", None, "", True, 3.9])
    def test_invalid_chunk_index_and_document_id_are_none(self, bad_int):
        chunk = _chunk(chunk_index=bad_int, document_id=bad_int)
        _, citations, _ = enforce_citations("[1]", [], [chunk])

        # 3.9 是有限数值，int() 合法 → 3；其余非法值一律 None
        expected = 3 if bad_int == 3.9 else None
        assert citations[0]["chunk_index"] == expected
        assert citations[0]["document_id"] == expected

    def test_missing_metadata_still_yields_empty_values(self):
        chunk = _chunk(metadata=None, chunk_index=None, document_id=None)
        _, citations, _ = enforce_citations("[1]", [], [chunk])

        assert citations[0]["page_num"] is None
        assert citations[0]["chunk_index"] is None
        assert citations[0]["document_id"] is None
        assert citations[0]["chunk_content"]


# ── 2. 旧构造方式 / 旧前端数据的兼容 ─────────────────────────


class TestBackwardCompatibility:
    def test_citation_dataclass_defaults(self):
        cit = Citation(chunk_id=1, document_title="旧文档")

        assert cit.page_num is None
        assert cit.chunk_index is None
        assert cit.document_id is None
        assert cit.chunk_content == ""

    def test_citation_item_accepts_legacy_payload(self):
        from app.schemas.query import CitationItem

        item = CitationItem(chunk_id=1, document_title="旧文档", content_snippet="摘要")

        assert item.page_num is None
        assert item.chunk_index is None
        assert item.document_id is None
        assert item.chunk_content == ""
        dumped = item.model_dump()
        assert dumped["chunk_content"] == ""
        assert dumped["page_num"] is None

    def test_citation_item_serializes_new_fields(self):
        from app.schemas.query import CitationItem

        item = CitationItem(
            chunk_id=7,
            document_title="产品手册",
            content_snippet="摘要",
            page_num=9,
            chunk_index=5,
            document_id=42,
            chunk_content="原文",
        )
        assert item.model_dump()["page_num"] == 9
        assert item.model_dump()["chunk_index"] == 5
        assert item.model_dump()["document_id"] == 42
        assert item.model_dump()["chunk_content"] == "原文"

    def test_as_optional_int_handles_infinity(self):
        """R7 顺手加固：float('inf') 转 int 抛 OverflowError，按非法值返回 None。"""
        from app.utils.citation import as_optional_int

        assert as_optional_int(float("inf")) is None
        assert as_optional_int(float("-inf")) is None
        assert as_optional_int(float("nan")) is None


# ── 3. Synthesizer 三个出口 ────────────────────────────────


class TestSynthesizerExports:
    @pytest.mark.asyncio
    async def test_sync_synthesize_returns_location(self):
        from app.services.agents.synthesizer import synthesizer_agent

        llm = _mock_llm('安装见[1]。\n\n```json\n{"confidence": 0.8}\n```')
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(synthesizer_agent, "llm", llm)
            result = await synthesizer_agent.synthesize({
                "question": "怎么安装",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence=0.8),
            })

        assert result["citation_valid"] is True
        assert len(result["citations"]) == 1
        _assert_location(result["citations"][0])

    @pytest.mark.asyncio
    async def test_stream_synthesize_returns_location(self):
        from app.services.agents.synthesizer import synthesizer_agent

        llm = _stream_llm(["安", "装见[1]。"])
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(synthesizer_agent, "llm", llm)
            result = None
            async for kind, payload in synthesizer_agent.synthesize_stream({
                "question": "怎么安装",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence=0.8),
            }):
                if kind == "result":
                    result = payload

        assert result is not None
        assert result["citation_valid"] is True
        _assert_location(result["citations"][0])

    @pytest.mark.asyncio
    async def test_report_synthesize_returns_location(self):
        from app.services.agents.synthesizer import synthesizer_agent

        llm = _mock_llm("# 安装报告\n\n安装步骤见[1]。\n\n## 参考文献\n[1] 《产品手册》")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(synthesizer_agent, "llm", llm)
            result = await synthesizer_agent.synthesize_report({
                "question": "安装报告",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence=0.8),
            })

        assert result["citation_valid"] is True
        _assert_location(result["citations"][0])


# ── 4. graph 输出（同步 result / 流式 result）───────────────


class TestGraphExports:
    def test_state_to_result_emits_location_fields(self):
        from app.graph import _state_to_result

        result = _state_to_result(
            {
                "answer": "安装见[1]。",
                "citations": [
                    Citation(
                        chunk_id=7,
                        document_title="产品手册",
                        section="3.2 安装",
                        content_snippet="摘要",
                        page_num=9,
                        chunk_index=5,
                        document_id=42,
                        chunk_content="原文",
                    )
                ],
                "confidence_score": 0.8,
            },
            latency_ms=1,
        )

        cit = result["citations"][0]
        assert cit["page_num"] == 9
        assert cit["chunk_index"] == 5
        assert cit["document_id"] == 42
        assert cit["chunk_content"] == "原文"

    @pytest.mark.asyncio
    async def test_stream_result_event_emits_location_fields(self, monkeypatch):
        from app import graph as G
        from app.services.agents import critic as c
        from app.services.agents import planner as p
        from app.services.agents import retrieval as r
        from app.services.agents import synthesizer as s

        async def fake_plan(question, history=None):
            return [SubQuery("子查询1")]

        async def fake_retrieve(state, db):
            return {"retrieved_chunks": [_chunk()], "current_query_index": 1}

        async def fake_critique(state):
            return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.9)}

        async def fake_stream(state):
            yield ("token", "安装见[1]。")
            yield ("result", {
                "answer": "安装见[1]。",
                "citations": [
                    Citation(
                        chunk_id=7,
                        document_title="产品手册",
                        section="3.2 安装",
                        content_snippet="摘要",
                        page_num=9,
                        chunk_index=5,
                        document_id=42,
                        chunk_content="原文",
                    )
                ],
                "confidence_score": 0.9,
                "citation_valid": True,
            })

        monkeypatch.setattr(p.planner_agent, "plan", fake_plan)
        monkeypatch.setattr(r.retrieval_agent, "retrieve", fake_retrieve)
        monkeypatch.setattr(c.critic_agent, "critique", fake_critique)
        monkeypatch.setattr(s.synthesizer_agent, "synthesize_stream", fake_stream)

        events = [evt async for evt in G.run_agentic_query_stream("问题", object())]
        cit = events[-1]["citations"][0]
        assert cit["page_num"] == 9
        assert cit["chunk_index"] == 5
        assert cit["document_id"] == 42
        assert cit["chunk_content"] == "原文"


# ── 5. 单轮检索路径 ────────────────────────────────────────


class TestSingleRoundSearch:
    @pytest.mark.asyncio
    async def test_single_round_citations_include_location(self, monkeypatch):
        from app.api import search as search_mod
        from app.services.retriever import RetrievalResult

        class _Embedding:
            def embed_query(self, _q):
                return [0.1] * 4

        class _Retriever:
            async def hybrid_search(self, *_args, **_kwargs):
                return [
                    RetrievalResult(
                        chunk_id=7,
                        content="安 装 说 明" * 40,
                        document_id=42,
                        document_title="产品手册",
                        metadata={"section": "3.2 安装", "page_num": 9},
                        chunk_index=5,
                        # 真实检索结果带精排分；F21 证据门限要求相关度达标才出引用
                        rerank_score=0.9,
                        vector_score=0.8,
                        final_score=0.8,
                    )
                ]

        monkeypatch.setattr(search_mod, "embedding_service", _Embedding())
        monkeypatch.setattr(search_mod, "retriever", _Retriever())

        result = await search_mod._single_round_search("怎么安装", 5, object())

        cit = result["citations"][0]
        assert cit["page_num"] == 9
        assert cit["chunk_index"] == 5
        assert cit["document_id"] == 42
        assert len(cit["content_snippet"]) == 100
        assert len(cit["chunk_content"]) == 280


# ── 6. 检索层：chunk_index 从数据库 chunk 带到 chunk dict ────


class TestRetrievalHydration:
    def test_retrieval_result_exposes_chunk_index(self):
        from app.services.retriever import RetrievalResult

        result = RetrievalResult(chunk_id=1)
        assert result.chunk_index == 0

    @pytest.mark.asyncio
    async def test_hydrate_results_fills_chunk_index(self):
        from app.services.retriever import retriever as ret

        class _ChunkRow:
            id = 7
            content = "内容"
            document_id = 42
            metadata_ = {"page_num": 9}
            chunk_index = 5

        class _Result:
            def all(self):
                return [(_ChunkRow(), "产品手册", "manual.pdf")]

        class _Db:
            async def execute(self, _stmt):
                return _Result()

        results = await ret._hydrate_results([(7, 0.9)], _Db(), {7: 0.5}, {7: 0.8})

        assert len(results) == 1
        assert results[0].chunk_index == 5
        assert results[0].metadata["page_num"] == 9


# ── 7. MCP 文本输出带页码 ──────────────────────────────────


class TestMcpLocationText:
    async def test_hybrid_search_shows_page_when_present(self, monkeypatch):
        import app.mcp_server as ms
        from app.mcp_server import mcp

        class _Chunk:
            chunk_id = 1
            content = "第一段证据内容"
            document_id = 1
            document_title = "年度报告"
            metadata = {"section": "1.2 营收", "page_num": 4}
            final_score = 0.9

        class _Embedding:
            def embed_query(self, _q):
                return [0.1] * 4

        class _Retriever:
            async def hybrid_search(self, *_a, **_kw):
                return [_Chunk()]

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

            async def execute(self, _q):
                from tests.fakes import FakeResult

                return FakeResult()

        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _Session())
        monkeypatch.setattr("app.services.embedding.embedding_service", _Embedding())
        monkeypatch.setattr("app.services.retriever.retriever", _Retriever())

        result = await mcp.call_tool("hybrid_search", {"query": "营收"})
        text = "\n".join(c.text for c in result.content)
        assert "[1] 《年度报告》 - 1.2 营收 · 第4页" in text

    async def test_agentic_search_shows_page_when_present(self, monkeypatch):
        import app.mcp_server as ms
        from app.mcp_server import mcp

        async def fake_run_agentic_query(question, db, thread_id=None, access_scope=None, top_k=5, filters=None):
            return {
                "answer": "营收增长[1]。",
                "citations": [
                    {"document_title": "年度报告", "section": "1.2 营收", "page_num": 4},
                    {"document_title": "技术白皮书"},
                ],
                "trace": {},
                "confidence_score": 0.8,
            }

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

            async def execute(self, _q):
                from tests.fakes import FakeResult

                return FakeResult()

        monkeypatch.setattr("app.graph.run_agentic_query", fake_run_agentic_query)
        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _Session())

        result = await mcp.call_tool("agentic_search", {"question": "营收如何"})
        text = "\n".join(c.text for c in result.content)
        assert "[1] 《年度报告》 - 1.2 营收 · 第4页" in text
        # 无页码的引用保持旧格式
        assert "[2] 《技术白皮书》" in text


# ── 8. 前端：定位信息 + 原文展开，且只用 textContent ─────────


class TestFrontendCitationCard:
    @staticmethod
    def _build_citation_card_source() -> str:
        js = (BACKEND_DIR / "static" / "js" / "app.js").read_text(encoding="utf-8")
        start = js.index("function buildCitationCard(c)")
        end = js.index("// 渲染一轮完整对话", start)
        return js[start:end]

    def test_card_renders_page_and_chunk_index(self):
        card = self._build_citation_card_source()
        assert "cite-loc" in card
        assert "第 ' + c.page_num + ' 页" in card
        assert "片段 #" in card
        # 缺字段的旧历史不渲染该行（typeof 数值判断）
        assert "typeof c.page_num === 'number'" in card
        assert "typeof c.chunk_index === 'number'" in card

    def test_card_offers_expandable_original_text(self):
        card = self._build_citation_card_source()
        assert "查看被引原文" in card
        assert "document.createElement('details')" in card
        assert "body.textContent = c.chunk_content" in card

    def test_card_never_uses_innerhtml(self):
        card = self._build_citation_card_source()
        assert "innerHTML" not in card

    def test_css_defines_location_and_original_styles(self):
        css = (BACKEND_DIR / "static" / "css" / "style.css").read_text(encoding="utf-8")
        assert ".citation-card .cite-loc" in css
        assert ".citation-card .cite-original" in css
