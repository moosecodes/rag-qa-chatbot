import { SSEParser } from "./sse";
import type { AppInfo, ChatEvent, ChatMessage, LibraryState, UploadResult } from "./types";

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

export async function fetchInfo(): Promise<AppInfo> {
  const res = await fetch("/api/info");
  if (!res.ok) throw await errorFrom(res);
  return res.json();
}

// ------------------------------------------------------------------ document library

const bearer = (token: string) => ({ Authorization: `Bearer ${token}` });

export async function fetchLibrary(): Promise<LibraryState> {
  const res = await fetch("/api/documents");
  if (!res.ok) throw await errorFrom(res);
  return res.json();
}

/** Resolves if the admin token is accepted, otherwise throws an ApiError. */
export async function checkAdmin(token: string): Promise<void> {
  const res = await fetch("/api/admin/check", { headers: bearer(token) });
  if (!res.ok) throw await errorFrom(res);
}

export async function uploadDocuments(
  files: File[],
  token: string,
): Promise<LibraryState & { results: UploadResult[] }> {
  const form = new FormData();
  for (const f of files) form.append("files", f, f.name);
  const res = await fetch("/api/documents", { method: "POST", headers: bearer(token), body: form });
  if (!res.ok) throw await errorFrom(res);
  return res.json();
}

export async function deleteDocument(name: string, token: string): Promise<LibraryState> {
  const res = await fetch(`/api/documents/${encodeURIComponent(name)}`, {
    method: "DELETE",
    headers: bearer(token),
  });
  if (!res.ok) throw await errorFrom(res);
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
  if (!res.ok || !res.body) throw await errorFrom(res);

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  const parser = new SSEParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    for (const event of parser.push(value)) onEvent(event);
  }
}
