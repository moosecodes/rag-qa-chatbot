import { SSEParser } from "./sse";
import type { AppInfo, ChatEvent, ChatMessage, LibraryState, UploadJob, UserInfo } from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public retryAfter?: number,
  ) {
    super(message);
  }
}

async function errorFrom(res: Response): Promise<ApiError> {
  let detail = `Request failed (${res.status})`;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") detail = body.detail;
    else if (Array.isArray(body.detail)) detail = "That message couldn't be sent. Try a shorter question.";
  } catch {
    /* non-JSON error body */
  }
  const retry = Number(res.headers.get("Retry-After"));
  return new ApiError(detail, res.status, Number.isFinite(retry) && retry > 0 ? retry : undefined);
}

/** Called whenever the server says the session is gone (401), so the app can show sign-in. */
let onUnauthorized: () => void = () => {};
export function setUnauthorizedHandler(fn: () => void) {
  onUnauthorized = fn;
}

async function failed(res: Response): Promise<ApiError> {
  if (res.status === 401) onUnauthorized();
  return errorFrom(res);
}

/** The signed-in user, or null when signed out. */
export async function fetchMe(): Promise<UserInfo | null> {
  const res = await fetch("/api/me");
  if (res.status === 401) return null;
  if (!res.ok) throw await errorFrom(res);
  return res.json();
}

/** Whether the sign-in page should offer "Try the demo". */
export async function fetchDemoAvailable(): Promise<boolean> {
  try {
    const res = await fetch("/api/demo");
    return res.ok && (await res.json()).available === true;
  } catch {
    return false;
  }
}

export async function startDemo(): Promise<void> {
  const res = await fetch("/api/auth/demo", { method: "POST" });
  if (!res.ok) throw await errorFrom(res);
}

export async function logout(): Promise<void> {
  await fetch("/api/auth/logout", { method: "POST" });
}

export async function fetchInfo(): Promise<AppInfo> {
  const res = await fetch("/api/info");
  if (!res.ok) throw await failed(res);
  return res.json();
}

// ------------------------------------------------------------------ document library

export async function fetchLibrary(): Promise<LibraryState> {
  const res = await fetch("/api/documents");
  if (!res.ok) throw await failed(res);
  return res.json();
}

/** Sends the files; indexing continues in the background (follow it with fetchJob). */
export async function uploadDocuments(files: File[]): Promise<LibraryState & { job: UploadJob }> {
  const form = new FormData();
  for (const f of files) form.append("files", f, f.name);
  const res = await fetch("/api/documents", { method: "POST", body: form });
  if (!res.ok) throw await failed(res);
  return res.json();
}

export async function fetchJob(id: string): Promise<UploadJob> {
  const res = await fetch(`/api/documents/jobs/${encodeURIComponent(id)}`);
  if (!res.ok) throw await failed(res);
  return res.json();
}

export async function deleteDocument(name: string): Promise<LibraryState> {
  const res = await fetch(`/api/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
  if (!res.ok) throw await failed(res);
  return res.json();
}

/** Prior completed question/answer pairs, in the shape the API expects. A question whose
 * answer failed (error, rate limit, stopped before any text) is dropped with it. */
export function toHistory(messages: ChatMessage[]): { role: string; content: string }[] {
  const out: { role: string; content: string }[] = [];
  for (let i = 0; i + 1 < messages.length; i++) {
    const q = messages[i];
    const a = messages[i + 1];
    if (q.role === "user" && a.role === "assistant") {
      if ((a.status === "done" || a.status === "stopped") && !a.error && a.content) {
        out.push({ role: "user", content: q.content }, { role: "assistant", content: a.content });
      }
      i++;
    }
  }
  return out.slice(-6);
}

export async function streamChat(
  message: string,
  history: { role: string; content: string }[],
  onEvent: (e: ChatEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history }),
    signal,
  });
  if (!res.ok || !res.body) throw await failed(res);

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  const parser = new SSEParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    for (const event of parser.push(value)) onEvent(event);
  }
}
