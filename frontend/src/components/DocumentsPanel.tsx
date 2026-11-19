import { useCallback, useEffect, useRef, useState, type DragEvent } from "react";
import { ApiError, deleteDocument, fetchJob, fetchLibrary, uploadDocuments } from "../api";
import { jobFileFraction, jobFileLabel } from "../jobs";
import type { LibraryState, UploadJob, UploadResult } from "../types";

const POLL_MS = 700;

interface Props {
  open: boolean;
  onClose: () => void;
  /** Called after the library changed (upload / delete) so the app can refresh its info. */
  onChanged: () => void;
  /** The signed-in account, shown so the user knows whose library this is. */
  email: string;
}

export function formatBytes(n: number): string {
  if (!n) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${Math.round(n / 1024)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

const message = (err: unknown) =>
  err instanceof ApiError ? err.message : "Couldn't reach the server. Please try again.";

const isSheet = (t: string) => t === "xlsx" || t === "xlsm" || t === "xls";

export default function DocumentsPanel({ open, onClose, onChanged, email }: Props) {
  const [library, setLibrary] = useState<LibraryState | null>(null);
  const [busy, setBusy] = useState(""); // "upload" (sending files) or the name being removed
  const [jobs, setJobs] = useState<UploadJob[]>([]); // uploads being indexed in the background
  const [error, setError] = useState("");
  const [results, setResults] = useState<UploadResult[]>([]);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  /** Add jobs we aren't following yet (e.g. after the panel is reopened mid-upload). */
  const follow = useCallback((incoming: UploadJob[]) => {
    setJobs((prev) => [...prev, ...incoming.filter((j) => !prev.some((p) => p.id === j.id))]);
  }, []);

  const refresh = useCallback(() => {
    fetchLibrary()
      .then((lib) => {
        setLibrary(lib);
        follow(lib.jobs ?? []);
      })
      .catch((e) => setError(message(e)));
  }, [follow]);

  // Follow running jobs until they finish, then show their results and refresh the library.
  const running = jobs.filter((j) => j.state === "running").map((j) => j.id).join(",");
  useEffect(() => {
    if (!running) return;
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      const ids = running.split(",");
      const updates = await Promise.all(ids.map((id) => fetchJob(id).catch(() => null)));
      if (cancelled) return;
      const finished: UploadJob[] = [];
      setJobs((prev) =>
        prev.flatMap((j) => {
          const u = updates[ids.indexOf(j.id)];
          if (u === undefined) return [j];
          if (u === null || u.state === "done") {
            if (u) finished.push(u);
            return []; // done, or forgotten by the server (e.g. it restarted)
          }
          return [u];
        }),
      );
      if (updates.some((u) => u === null || u.state === "done")) {
        setResults((prev) => [...prev, ...finished.flatMap((j) => j.results)]);
        refresh();
        onChanged();
      }
    }, POLL_MS);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [jobs, running, refresh, onChanged]);

  useEffect(() => {
    if (!open) return;
    setError("");
    refresh();
    closeRef.current?.focus();
  }, [open, refresh]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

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
      const res = await uploadDocuments(ok);
      setLibrary(res);
      follow([res.job]);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy("");
      if (fileRef.current) fileRef.current.value = "";
    }
  };

  const remove = async (name: string) => {
    if (!window.confirm(`Remove “${name}”? Its passages will no longer be used.`)) return;
    setBusy(name);
    setError("");
    try {
      setLibrary(await deleteDocument(name));
      setResults((prev) => prev.filter((r) => r.name !== name));
      onChanged();
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy("");
    }
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    if (!busy) upload(e.dataTransfer.files);
  };

  if (!open) return null;
  const docs = library?.documents ?? [];
  const indexed = docs.filter((d) => !d.error).length;
  const usage = library
    ? [
        library.max_docs ? `${docs.length} of ${library.max_docs} documents` : `${indexed} documents`,
        library.max_user_mb
          ? `${formatBytes(library.used_bytes) || "0 MB"} of ${library.max_user_mb} MB`
          : formatBytes(library.used_bytes),
      ]
        .filter(Boolean)
        .join(" · ")
    : "";

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <section className="modal docs" role="dialog" aria-modal="true" aria-labelledby="docs-title">
        <header className="modal-head">
          <h2 id="docs-title">{library?.read_only ? "Demo documents" : "My documents"}</h2>
          <button ref={closeRef} type="button" className="icon-btn" onClick={onClose} aria-label="Close documents">
            ✕
          </button>
        </header>

        {error && (
          <p className="msg-error" role="alert">
            {error}
          </p>
        )}
        {library?.sync_error && (
          <p className="msg-warn" role="status">
            {library.sync_error}
          </p>
        )}

        {library?.read_only ? (
          <p className="privacy-note">
            This is the shared demo library, so it's read-only. Sign in with Google to upload your own documents,
            which only your account can see.
          </p>
        ) : (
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
              Uploading…
            </p>
          ) : (
            <>
              <p>
                <strong>Drop files here</strong> or{" "}
                <button type="button" className="link-btn" onClick={() => fileRef.current?.click()} disabled={!library}>
                  choose files
                </button>
              </p>
              <p className="dropzone-hint">
                PDF, Word (.docx, .doc), Excel (.xlsx, .xlsm, .xls) or a .zip of them · up to {library?.max_upload_mb}{" "}
                MB per upload. A file with the same name replaces the old one.
              </p>
            </>
          )}
          <input
            ref={fileRef}
            type="file"
            multiple
            accept={library?.accepted.join(",") ?? ""}
            hidden
            onChange={(e) => upload(e.target.files)}
          />
        </div>
        {jobs.length > 0 && (
          <ul className="jobs" aria-label="Indexing progress" aria-live="polite">
            {jobs.flatMap((j) =>
              j.files.map((f, i) => {
                const frac = jobFileFraction(f);
                return (
                  <li key={`${j.id}-${i}`}>
                    <div className="job-row">
                      <strong title={f.name}>{f.name}</strong>
                      <span className="muted">
                        {f.current && f.current !== f.name ? `${f.current}: ` : ""}
                        {jobFileLabel(f)}
                      </span>
                    </div>
                    <div
                      className={`job-bar${frac === null ? " is-indeterminate" : ""}`}
                      role="progressbar"
                      aria-label={`Indexing ${f.name}`}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={frac === null ? undefined : Math.round(frac * 100)}
                    >
                      <span style={frac === null ? undefined : { width: `${frac * 100}%` }} />
                    </div>
                  </li>
                );
              }),
            )}
          </ul>
        )}
        <p className="privacy-note">
          Signed in as <strong>{email}</strong>. Only this account can see and search these documents.
        </p>

          </>
        )}

        {results.length > 0 && (
          <ul className="results" aria-label="Upload results">
            {results.map((r, i) => (
              <li key={`${r.name}-${i}`} className={r.status === "error" ? "is-error" : ""}>
                <strong>{r.name}</strong>
                {r.from_zip && <span className="muted"> from {r.from_zip}</span>}
                <span className="muted"> — {r.status === "error" ? r.message : `${r.status}, ${r.chunks} chunks`}</span>
              </li>
            ))}
          </ul>
        )}

        <h3 className="docs-subhead">Library{usage ? ` · ${usage}` : ""}</h3>
        {library === null ? (
          <p className="sources-empty">Loading…</p>
        ) : docs.length === 0 ? (
          <p className="sources-empty">No documents yet. Upload PDFs, Word documents or spreadsheets above.</p>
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
                          isSheet(d.type) ? `${d.pages} rows` : d.type === "pdf" ? `${d.pages} pages` : `${d.pages} sections`,
                          `${d.chunks} chunks`,
                          formatBytes(d.bytes),
                        ]
                          .filter(Boolean)
                          .join(" · ")}
                  </span>
                </div>
                {!library.read_only && (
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
