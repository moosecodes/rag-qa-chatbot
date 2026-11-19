"""The signed-in user's own document library: list, upload, open the original, remove.
Demo guests can list and open the shared demo library, but not change it.

Uploads are indexed in the background (server/jobs.py): POST returns 202 with a job, and
GET /api/documents/jobs/{id} reports progress until the per-file results are in."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import UploadFile  # what request.form() returns

from rag_chatbot.ingest import supported_files
from rag_chatbot.library import ACCEPTED_EXTS, safe_name

from ..auth import User
from ..context import ctx, owner_workspace, workspace
from ..settings import WebSettings
from ..users import Workspace

log = logging.getLogger("server")
router = APIRouter(prefix="/api/documents")

MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xlsm": "application/vnd.ms-excel.sheet.macroEnabled.12",
    ".doc": "application/msword",
    ".xls": "application/vnd.ms-excel",
}


def library_state(request: Request, user: User, ws: Workspace) -> dict:
    c = ctx(request)
    web: WebSettings = c.web
    return {
        "read_only": user.demo,
        "documents": ws.library.list(),
        "chunks": ws.bot.store.count(),
        "accepted": sorted(ACCEPTED_EXTS),
        "max_upload_mb": web.max_upload_mb,
        "max_docs": web.max_user_docs,
        "max_user_mb": web.max_user_mb,
        "used_bytes": ws.library.used_bytes(),
        "sync_error": ws.sync_error,
        # uploads still being indexed, so a reopened panel can keep showing progress
        "jobs": [] if user.demo else [j.to_dict() for j in c.jobs.active(user.id)],
    }


@router.get("")
def list_documents(request: Request):
    user, ws = workspace(request)
    return library_state(request, user, ws)


@router.post("")
async def upload_documents(request: Request):
    # Sign-in and size are checked before the body is read, so anonymous clients can't
    # make the server spool large uploads to disk.
    web = ctx(request).web
    user, ws = owner_workspace(request)
    limit = web.max_upload_mb * 1024 * 1024
    try:
        length = int(request.headers.get("content-length", ""))
    except ValueError:
        return JSONResponse({"detail": "Content-Length is required."}, status_code=411)
    if length > limit:
        return JSONResponse({"detail": f"Uploads are limited to {web.max_upload_mb} MB "
                                       "per request."}, status_code=413)
    try:
        form = await request.form(max_files=web.max_upload_files, max_fields=10)
    except Exception:  # malformed multipart, too many files
        return JSONResponse({"detail": "Could not read the upload (send multipart "
                                       f"'files', at most {web.max_upload_files})."},
                            status_code=400)
    try:
        files = [f for f in form.getlist("files") if isinstance(f, UploadFile)]
        if not files:
            return JSONResponse({"detail": "No files were uploaded."}, status_code=400)
        uploads = [(f.filename or "document", await f.read()) for f in files]
    finally:
        await form.close()
    job = ctx(request).jobs.submit(user.id, ws.library, uploads, who=user.email)
    if job is None:
        return JSONResponse({"detail": "Your earlier uploads are still being indexed. Try "
                                       "again when they finish."}, status_code=429)
    return JSONResponse({"job": job.to_dict(), **library_state(request, user, ws)},
                        status_code=202)


@router.get("/jobs/{job_id}")
def upload_job(job_id: str, request: Request):
    """Progress of an upload, then its per-file results (only for whoever started it)."""
    user, _ = owner_workspace(request)
    job = ctx(request).jobs.get(job_id, user.id)
    if job is None:
        return JSONResponse({"detail": "No such upload."}, status_code=404)
    return job.to_dict()


@router.get("/{name}/file")
def document_file(name: str, request: Request):
    """The original file, from the caller's own library only (demo guests: the demo
    library). PDFs open inline for the citation viewer; other types download."""
    _, ws = workspace(request)
    wanted = safe_name(name)
    path = next((p for p in supported_files(ws.library.docs_dir) if p.name == wanted), None)
    if path is None:
        return JSONResponse({"detail": "No such document."}, status_code=404)
    ext = path.suffix.lower()
    return FileResponse(path, media_type=MEDIA_TYPES.get(ext, "application/octet-stream"),
                        filename=path.name,
                        content_disposition_type="inline" if ext == ".pdf" else "attachment",
                        headers={"Cache-Control": "private, no-store"})


@router.delete("/{name}")
def delete_document(name: str, request: Request):
    user, ws = owner_workspace(request)
    if not ws.library.remove(name):
        return JSONResponse({"detail": "No such document."}, status_code=404)
    log.info("deleted by %s: %s", user.email, name)
    return library_state(request, user, ws)
