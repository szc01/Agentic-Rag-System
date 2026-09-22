"""
查询最近失败的文档，并尝试本地复现解析过程。
用法：
    D:\python3.10\python.exe scripts/check_failed_document.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.database import AsyncSessionLocal
from app.models.document import Document
from sqlalchemy import select, desc
from app.services.parser import parser
from app.services.chunker import chunker


async def main():
    async with AsyncSessionLocal() as db:
        stmt = select(Document).order_by(desc(Document.created_at)).limit(10)
        result = await db.execute(stmt)
        rows = result.scalars().all()

        print(f"最近 {len(rows)} 条文档记录:\n")
        for d in rows:
            print(f"ID={d.id} | {d.filename} | status={d.status} | type={d.file_type} | size={d.file_size} | chunks={d.total_chunks}")

        # 找到失败的 HTML 文档
        target = next((d for d in rows if d.status != "ready" and d.file_type in ("html", "htm")), None)
        if target is None:
            print("\n没有非就绪的 HTML 文档")
            return

        print(f"\n=== 复现解析: {target.file_path} ===")
        if not Path(target.file_path).exists():
            print(f"✗ 物理文件不存在: {target.file_path}")
            return

        try:
            blocks = list(parser.parse(target.file_path))
            print(f"✓ 解析成功，得到 {len(blocks)} 个 block")
            if blocks:
                print(f"  第一个 block 前 100 字: {blocks[0].content[:100]!r}")
        except Exception as e:
            print(f"✗ 解析失败: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            return

        print("\n=== 尝试分片 ===")
        try:
            block_dicts = [{"content": b.content, "metadata": b.metadata} for b in blocks]
            chunks = chunker.chunk_blocks(block_dicts, document_id=target.id)
            print(f"✓ 分片成功，得到 {len(chunks)} 个 chunk")
        except Exception as e:
            print(f"✗ 分片失败: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
