"""Keep deletion from racing an in-process conversation stream."""
import asyncio
from contextlib import asynccontextmanager
from weakref import WeakValueDictionary

from fastapi import HTTPException

_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


@asynccontextmanager
async def conversation_operation(session_id: str, *, deletion: bool = False):
    lock = _locks.setdefault(session_id, asyncio.Lock())
    if deletion and lock.locked():
        raise HTTPException(409, 'Conversation is busy; wait for the current reply to finish')
    async with lock:
        yield
