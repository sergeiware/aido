"""watchdog file-change monitor for the aido editor.

Monitors a directory for modifications to the currently-open document and
pushes Server-Sent Events to connected browser clients.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from watchdog.events import FileModifiedEvent, FileSystemEventHandler
from watchdog.observers import Observer


class DocChangeHandler(FileSystemEventHandler):
    """Emit an asyncio event whenever the monitored file is modified on disk."""

    def __init__(self, doc_path: str, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self._doc_path = os.path.abspath(doc_path)
        self._loop = loop
        self._event = asyncio.Event()

    def on_modified(self, event: FileModifiedEvent) -> None:
        if os.path.abspath(event.src_path) == self._doc_path:
            self._loop.call_soon_threadsafe(self._event.set)

    async def wait(self) -> None:
        """Block until the file is modified, then reset the event."""
        await self._event.wait()
        self._event.clear()


class FileWatcher:
    """Lifecycle manager for a watchdog Observer monitoring one file's directory."""

    def __init__(self, doc_path: str, loop: asyncio.AbstractEventLoop) -> None:
        self._doc_path = doc_path
        self._handler = DocChangeHandler(doc_path, loop)
        self._observer = Observer()
        watch_dir = str(Path(doc_path).parent)
        self._observer.schedule(self._handler, watch_dir, recursive=False)

    def start(self) -> None:
        self._observer.start()

    def stop(self) -> None:
        self._observer.stop()
        self._observer.join()

    @property
    def handler(self) -> DocChangeHandler:
        return self._handler
