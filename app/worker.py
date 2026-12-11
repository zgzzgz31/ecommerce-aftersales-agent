"""Durable single-instance worker entry point."""

import asyncio
import logging

from app.config import settings
from app.jobs.runner import run_worker


async def main() -> None:
    logging.basicConfig(level=settings.log_level)
    await run_worker()


if __name__ == "__main__":
    asyncio.run(main())
