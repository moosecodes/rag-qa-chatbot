import { useCallback, useEffect, useRef, useState, type DragEvent, type FormEvent } from "react";
import { ApiError, checkAdmin, deleteDocument, fetchLibrary, uploadDocuments } from "../api";
import type { LibraryState, UploadResult } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  /** Called after the library changed (upload / delete) so the app can refresh its info. */
  onChanged: () => void;
}

// Kept for this browser tab only; never in localStorage.
const TOKEN_KEY = "rag-admin-token";

function readToken(): string {
  try {
    return sessionStorage.getItem(TOKEN_KEY) ?? "";
  } catch {
    return "";
  }
}

function writeToken(token: string) {
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage blocked: the token just won't survive a reload */
  }
}

export function formatBytes(n: number): string {
  if (!n) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${Math.round(n / 1024)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

const message = (err: unknown) =>
  err instanceof ApiError ? err.message : "Couldn't reach the server. Please try again.";

export default function DocumentsPanel({ open, onClose, onChanged }: Props) {
  const [library, setLibrary] = useState<LibraryState | null>(null);
  const [token, setToken] = useState(readToken);
  const [tokenInput, setTokenInput] = useState("");
  const [isAdmin, setIsAdmin] = useState(false);
  const [busy, setBusy] = useState<"" | "auth" | "upload" | string>("");
  const [error, setError] = useState("");
  const [results, setResults] = useState<UploadResult[]>([]);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  const refresh = useCallback(() => {
    fetchLibrary()
      .then(setLibrary)
      .catch((e) => setError(message(e)));
  }, []);

  useEffect(() => {
    if (!open) return;
    setError("");
    refresh();
    closeRef.current?.focus();
  }, [open, refresh]);

  // Re-validate a token remembered from earlier in this tab.
  useEffect(() => {
    if (!open || !token || isAdmin) return;
    checkAdmin(token)
      .then(() => setIsAdmin(true))
      .catch(() => {
        writeToken("");
        setToken("");
      });
  }, [open, token, isAdmin]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const signIn = async (e: FormEvent) => {
    e.preventDefault();
    const t = tokenInput.trim();
    if (!t) return;
    setBusy("auth");
    setError("");
    try {
      await checkAdmin(t);
      writeToken(t);
      setToken(t);
      setIsAdmin(true);
      setTokenInput("");
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy("");
    }
  };

  const signOut = () => {
    writeToken("");
    setToken("");
    setIsAdmin(false);
    setResults([]);
  };

  const upload = async (list: FileList | File[] | null) => {
    const files = Array.from(list ?? []);
    if (!files.length || !library) return;
    const accepted = new Set(library.accepted);
    const rejected = files.filter((f) => !accepted.has(extOf(f.name)));
    const ok = files.filter((f) => accepted.has(extOf(f.name)));
    const total = ok.reduce((n, f) => n + f.size, 0);
    setError("");
    setResults(
      rejected.map((f) => ({
        name: f.name, status: "error", pages: 0, chunks: 0, from_zip: "",
        message: `unsupported file type ${extOf(f.name) || "(none)"}`,
      })),
    );
    if (!ok.length) return;
    if (total > library.max_upload_mb * 1024 * 1024) {
      setError(`That's ${formatBytes(total)}; uploads are limited to ${library.max_upload_mb} MB at a time.`);
      return;
    }
    setBusy("upload");
    try {
      const res = await uploadDocuments(ok, token);
      setLibrary(res);
      setResults((prev) => [...prev, ...res.results]);
      onChanged();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) signOut();
      setError(message(err));
    } finally {
      setBusy("");
      if (fileRef.current) fileRef.current.value = "";
    }
  };

  const remove = async (name: string) => {
    if (!window.confirm(`Remove “${name}” from the library? Its passages will no longer be used.`)) return;
    setBusy(name);
    setError("");
    try {
      setLibrary(await deleteDocument(name, token));
      setResults((prev) => prev.filter((r) => r.name !== name));
      onChanged();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) signOut();
      setError(message(err));
    } finally {
      setBusy("");
    }
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    if (isAdmin && !busy) upload(e.dataTransfer.files);
  };

  if (!open) return null;
  const docs = library?.documents ?? [];
  const accept = library?.accepted.join(",") ?? "";

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <section className="modal docs" role="dialog" aria-modal="true" aria-labelledby="docs-title">
        <header className="modal-head">
          <h2 id="docs-title">Documents</h2>
          <button ref={closeRef} type="button" className="icon-btn" onClick={onClose} aria-label="Close documents">
            ✕
          </button>
        </header>

        {error && <p className="msg-error" role="alert">{error}</p>}

        {library?.uploads_enabled && !isAdmin && (
          <form className="admin-form" onSubmit={signIn}>
            <label htmlFor="admin-token">Admin token</label>
            <div className="admin-row">
              <input
                id="admin-token"
                type="password"
                autoComplete="current-password"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="Paste the token to upload or remove documents"
              />
              <button type="submit" className="btn btn-send" disabled={!tokenInput.trim() || busy === "auth"}>
                {busy === "auth" ? "Checking…" : "Unlock"}
              </button>
            </div>
          </form>
        )}

        {isAdmin && (
          <>
            <div
              className={`dropzone${dragging ? " is-dragging" : ""}${busy === "upload" ? " is-busy" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
            >
              {busy === "upload" ? (
                <p className="status">
                  <span className="dots" aria-hidden="true">
                    <i />
                    <i />
                    <i />
                  </span>
                  Uploading and indexing… large files can take a minute.
                </p>
              ) : (
                <>
                  <p>
                    <strong>Drop files here</strong> or{" "}
                    <button type="button" className="link-btn" onClick={() => fileRef.current?.click()}>
                      choose files
                    </button>
                  </p>
                  <p className="dropzone-hint">
                    PDF, Word (.docx, .doc), Excel (.xlsx, .xlsm, .xls) or a .zip of them · up to{" "}
                    {library?.max_upload_mb} MB per upload. A file with the same name replaces the old one.
                  </p>
                </>
              )}
              <input
                ref={fileRef}
                type="file"
                multiple
                accept={accept}
                hidden
                onChange={(e) => upload(e.target.files)}
              />
            </div>
            <div className="admin-status">
              <span>Signed in as admin</span>
              <button type="button" className="link-btn" onClick={signOut}>
                Sign out
              </button>
            </div>
          </>
        )}

        {results.length > 0 && (
          <ul className="results" aria-label="Upload results">
            {results.map((r, i) => (
              <li key={`${r.name}-${i}`} className={r.status === "error" ? "is-error" : ""}>
                <strong>{r.name}</strong>
                {r.from_zip && <span className="muted"> from {r.from_zip}</span>}
                <span className="muted">
                  {" "}
                  — {r.status === "error" ? r.message : `${r.status}, ${r.chunks} chunks`}
                </span>
              </li>
            ))}
          </ul>
        )}

        <h3 className="docs-subhead">
          Library{library ? ` · ${docs.filter((d) => !d.error).length} indexed, ${library.chunks} chunks` : ""}
        </h3>
        {library === null ? (
          <p className="sources-empty">Loading…</p>
        ) : docs.length === 0 ? (
          <p className="sources-empty">
            No documents yet.{" "}
            {library.uploads_enabled
              ? "An admin can upload PDFs, Word documents and spreadsheets here."
              : "Uploads are disabled on this server (ADMIN_TOKEN is not set)."}
          </p>
        ) : (
          <ul className="doc-list">
            {docs.map((d) => (
              <li key={d.name} className={d.error ? "is-error" : ""}>
                <span className="doc-type">{d.type || "?"}</span>
                <div className="doc-main">
                  <strong title={d.name}>{d.name}</strong>
                  <span>
                    {d.error
                      ? `Not indexed: ${d.error}`
                      : [
                          d.type === "xlsx" || d.type === "xlsm" || d.type === "xls"
                            ? `${d.pages} rows`
                            : d.type === "pdf"
                              ? `${d.pages} pages`
                              : `${d.pages} sections`,
                          `${d.chunks} chunks`,
                          formatBytes(d.bytes),
                        ]
                          .filter(Boolean)
                          .join(" · ")}
                  </span>
                </div>
                {isAdmin && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-danger"
                    onClick={() => remove(d.name)}
                    disabled={!!busy}
                    aria-label={`Remove ${d.name}`}
                  >
                    {busy === d.name ? "Removing…" : "Remove"}
                  </button>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}

function extOf(name: string): string {
  const i = name.lastIndexOf(".");
  return i > 0 ? name.slice(i).toLowerCase() : "";
}
