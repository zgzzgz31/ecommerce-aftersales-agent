"""Managed async SQLite checkpoint saver lifecycle."""

from pathlib import Path

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.config import settings


class ManagedAsyncSqliteSaver(AsyncSqliteSaver):
    """AsyncSqliteSaver that owns and closes the connection it was built with."""

    def __init__(self, connection: aiosqlite.Connection):
        super().__init__(connection)
        self._closed = False

    async def aclose(self) -> None:
        if not self._closed:
            await self.conn.close()
            self._closed = True

    async def __aenter__(self) -> "ManagedAsyncSqliteSaver":
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.aclose()


async def create_checkpointer(path: str | None = None) -> AsyncSqliteSaver:
    """Create an initialized saver; close it with ``await saver.aclose()``."""

    resolved_path = Path(path or settings.workflow_checkpoint_path).expanduser()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    connection = await aiosqlite.connect(str(resolved_path))
    saver = ManagedAsyncSqliteSaver(connection)
    try:
        await saver.setup()
    except BaseException:
        await connection.close()
        raise
    return saver
