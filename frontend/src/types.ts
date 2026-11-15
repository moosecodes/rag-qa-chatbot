// Mirrors the event contract of rag_chatbot.chat.RAGChatbot.ask_stream / server.app.

export interface Source {
  n: number;
  citation: string;
  section: string;
  pages: string;
  similarity: number;
  text: string;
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

export interface AppInfo {
  title: string;
  document: string;
  chat_model: string;
  chunks: number;
  max_question_chars: number;
  suggestions: string[];
}
