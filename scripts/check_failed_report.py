"""
查询最近失败的调研报告，打印数据库里记录的 error 字段。
用法（在项目根目录执行，已激活 venv 或未激活都行）：
    D:\python3.10\python.exe scripts/check_failed_report.py
"""
import asyncio
import sys
from pathlib import Path

# 让脚本能导入 backend/app
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import settings
from app.database import AsyncSessionLocal
from sqlalchemy import select, desc
from app.models.report import Report


async def main():
    async with AsyncSessionLocal() as db:
        stmt = (
            select(Report)
            .where(Report.status == "failed")
            .order_by(desc(Report.created_at))
            .limit(5)
        )
        result = await db.execute(stmt)
        rows = result.scalars().all()

        if not rows:
            print("✓ 数据库里最近没有 status='failed' 的报告")
            return

        print(f"最近 {len(rows)} 条失败报告:\n")
        for r in rows:
            print(f"ID: {r.id}")
            print(f"主题: {r.topic}")
            print(f"深度: {r.depth}")
            print(f"创建时间: {r.created_at}")
            print(f"完成时间: {r.completed_at}")
            print(f"错误信息:\n{r.error or '(空)'}")
            print("-" * 60)


if __name__ == "__main__":
    # 打印实际使用的配置（不暴露完整 key）
    key = settings.openai_api_key
    masked = key[:8] + "..." + key[-4:] if len(key) > 12 else "未配置"
    print(f"[config] 使用 .env: {settings.model_config.get('env_file') or '系统环境变量'}")
    print(f"[config] BASE_URL: {settings.openai_base_url}")
    print(f"[config] MODEL: {settings.llm_model}")
    print(f"[config] API_KEY: {masked}\n")
    asyncio.run(main())
