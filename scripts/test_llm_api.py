"""
测试当前 .env 中 LLM API（默认 DeepSeek）是否可连通、模型名是否有效。
用法：
    D:\python3.10\python.exe scripts/test_llm_api.py
注意：会实际调用一次 API，消耗极少 token。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import settings
from openai import AsyncOpenAI


async def main():
    key = settings.openai_api_key
    masked = key[:8] + "..." + key[-4:] if len(key) > 12 else "未配置"
    print(f"BASE_URL: {settings.openai_base_url}")
    print(f"MODEL:    {settings.llm_model}")
    print(f"API_KEY:  {masked}\n")

    client = AsyncOpenAI(api_key=key, base_url=settings.openai_base_url)

    print("--- 1. 拉取可用模型列表（不消耗 token） ---")
    try:
        models = await client.models.list()
        ids = [m.id for m in models.data]
        print(f"可用模型数: {len(ids)}")
        if settings.llm_model in ids:
            print(f"✓ 模型 {settings.llm_model} 在可用列表中")
        else:
            print(f"✗ 模型 {settings.llm_model} 不在列表中")
            print("前 10 个可用模型:", ids[:10])
    except Exception as e:
        print(f"拉取模型列表失败: {type(e).__name__}: {e}")

    print("\n--- 2. 发送一个极简 completion（消耗 token） ---")
    try:
        resp = await client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
        )
        print(f"✓ API 调用成功")
        print(f"  返回模型: {resp.model}")
        print(f"  回复内容: {resp.choices[0].message.content}")
    except Exception as e:
        print(f"✗ API 调用失败: {type(e).__name__}: {e}")


if __name__ == "__main__":
    asyncio.run(main())
