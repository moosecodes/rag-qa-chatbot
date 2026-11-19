// Mirrors the event contract of rag_chatbot.chat.RAGChatbot.ask_stream / server.app.

export interface Source {
  n: number;
  citation: string;
  section: string;
  pages: string;
  similarity: number;
  text: string;
  document?: string; // file the passage came from
  location?: string; // "p. 12", "rows 4–9" or "" (Word files have no page numbers)
  pdf_pages?: string; // 1-based physical PDF pages, "54,55" ("" if unknown / not a PDF)
}

export interface Metrics {
  latency_s?: number;
  retrieval_s?: number;
  generation_s?: number;
  retrieved_chunks?: number;
  top_similarity?: number | null;
  total_tokens?: number;
  cost_usd?: number;
}

export type ChatEvent =
  | { type: "meta"; standalone_question: string; sources: Source[] }
  | { type: "token"; text: string }
  | {
      type: "done";
      answer: string;
      refused: boolean;
      error: string | null;
      metrics: Metrics;
    };

export type Status = "searching" | "streaming" | "done" | "error" | "stopped";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  status?: Status;
  sources?: Source[];
  standaloneQuestion?: string;
  refused?: boolean;
  metrics?: Metrics;
  error?: string;
}

export interface UserInfo {
  email: string; // empty for demo guests
  name: string;
  demo?: boolean; // a guest in the shared, read-only demo library
}

export interface AppInfo {
  title: string;
  version: string;
  user: UserInfo;
  documents: string[];
  chat_model: string;
  chunks: number;
  max_question_chars: number;
  suggestions: string[];
  sync_error: string; // set while the user's documents couldn't be indexed
}

export interface DocumentInfo {
  name: string;
  type: string;
  pages: number;
  chunks: number;
  bytes: number;
  indexed_at: string;
  error: string; // set when the file is in the library but could not be indexed
}

export interface LibraryState {
  read_only: boolean; // the demo library
  documents: DocumentInfo[];
  chunks: number;
  accepted: string[];
  max_upload_mb: number;
  max_docs: number; // per user (0 = unlimited)
  max_user_mb: number; // per user (0 = unlimited)
  used_bytes: number;
  sync_error: string;
  jobs: UploadJob[]; // uploads still being indexed
}

/** One uploaded file's indexing progress (a ZIP is one entry; `current` is the member). */
export interface JobFile {
  name: string;
  state: "queued" | "indexing" | "done";
  current: string;
  done: number; // chunks embedded so far
  total: number; // chunks in `current` (0 while it is being read)
}

export interface UploadJob {
  id: string;
  state: "running" | "done";
  files: JobFile[];
  results: UploadResult[];
}

export interface UploadResult {
  name: string;
  status: "added" | "replaced" | "error";
  pages: number;
  chunks: number;
  message: string;
  from_zip: string;
}
