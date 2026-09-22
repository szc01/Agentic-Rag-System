"""测试用假对象：不依赖 Postgres 的 DB 替身与 User 工厂。

原先每个测试类各写一份 FakeResult / FakeSession，这里统一收敛；
`fake_db_override()` 的返回值可直接塞进 `app.dependency_overrides[get_db]`。
"""
from app.models.user import User


class FakeResult:
    """SQLAlchemy Result 的最小替身：覆盖当前代码用到的几种取数方式。"""

    def __init__(self, one=None, rows=None):
        self._one = one
        self._rows = rows if rows is not None else []

    def scalar_one_or_none(self):
        return self._one

    def scalar(self):
        return 0

    def scalars(self):
        return self

    def all(self):
        return self._rows


class FakeSession:
    """AsyncSession 的最小替身：execute 恒返回同一个 Result，commit 记录调用次数。"""

    def __init__(self, one=None, rows=None):
        self._one = one
        self._rows = rows
        self.committed = 0

    async def execute(self, _query):
        return FakeResult(self._one, self._rows)

    async def commit(self):
        self.committed += 1

    async def close(self):
        return None


def fake_db_override(user=None):
    """返回一个可赋给 dependency_overrides[get_db] 的异步生成器函数。"""

    async def override():
        yield FakeSession(one=user)

    return override


def make_user(username="alice", role="analyst", is_active=True, password_hash="x",
              token_version=0):
    """构造未落库的 User（列默认值只在 INSERT 时生效，所以要显式给 is_active）。"""
    return User(
        username=username,
        password_hash=password_hash,
        role=role,
        is_active=is_active,
        token_version=token_version,
    )
