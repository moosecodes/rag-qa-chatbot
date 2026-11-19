import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, fetchInfo, fetchMe, logout, setUnauthorizedHandler, streamChat, toHistory } from "./api";
import Composer from "./components/Composer";
import DocumentsPanel from "./components/DocumentsPanel";
import SignIn from "./components/SignIn";
import Message from "./components/Message";
import SourcesPanel from "./components/SourcesPanel";
import type { AppInfo, ChatEvent, ChatMessage, UserInfo } from "./types";

let idCounter = 0;
const newId = () => `m${Date.now().toString(36)}${(idCounter++).toString(36)}`;

const normalize = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

function friendlyError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 429 || err.status === 503) {
      const wait = err.retryAfter ? ` Try again in ${formatWait(err.retryAfter)}.` : "";
      return `${err.message}${wait}`;
    }
    return err.message;
  }
  return "Couldn't reach the server. Check your connection and try again.";
}

function formatWait(seconds: number): string {
  if (seconds < 90) return `${seconds} seconds`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} minutes`;
  return `${Math.round(seconds / 3600)} hours`;
}

/** Reads (and removes) ?auth_error=... left by a failed Google sign-in. */
function takeAuthError(): string {
  const url = new URL(window.location.href);
  const code = url.searchParams.get("auth_error") ?? "";
  if (code) {
    url.searchParams.delete("auth_error");
    window.history.replaceState(null, "", url.pathname + url.search + url.hash);
  }
  return code;
}

export default function App() {
  const [user, setUser] = useState<UserInfo | null | undefined>(undefined); // undefined = checking
  const [authError] = useState(takeAuthError);

  useEffect(() => {
    setUnauthorizedHandler(() => setUser(null)); // session expired mid-use
    fetchMe()
      .then(setUser)
      .catch(() => setUser(null));
  }, []);

  if (user === undefined) return <div className="signin" aria-busy="true" />;
  if (user === null)
    return (
      <SignIn
        error={authError}
        onDemoStarted={() =>
          fetchMe()
            .then(setUser)
            .catch(() => setUser(null))
        }
      />
    );
  return (
    <ChatApp
      user={user}
      onSignOut={async () => {
        await logout().catch(() => {});
        setUser(null);
      }}
    />
  );
}

function ChatApp({ user, onSignOut }: { user: UserInfo; onSignOut: () => void }) {
  const [info, setInfo] = useState<AppInfo | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [activeSource, setActiveSource] = useState<number | null>(null);
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [docsOpen, setDocsOpen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);

  const loadInfo = useCallback(() => {
    fetchInfo().then(setInfo).catch(() => setInfo(null));
  }, []);

  useEffect(loadInfo, [loadInfo]);

  // Keep the newest text in view while streaming, unless the user scrolled up to read.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const onScroll = () => {
    const el = scrollRef.current;
    if (el) stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  const patch = useCallback((id: string, fn: (m: ChatMessage) => ChatMessage) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? fn(m) : m)));
  }, []);

  const send = useCallback(
    async (text: string) => {
      const question = text.trim();
      if (!question || busy) return;

      const history = toHistory(messages);
      const user: ChatMessage = { id: newId(), role: "user", content: question };
      const reply: ChatMessage = { id: newId(), role: "assistant", content: "", status: "searching" };
      setMessages((prev) => [...prev, user, reply]);
      setSelectedId(reply.id);
      setActiveSource(null);
      setInput("");
      setBusy(true);
      stickToBottom.current = true;

      const controller = new AbortController();
      abortRef.current = controller;

      const onEvent = (e: ChatEvent) => {
        if (e.type === "meta") {
          const rewritten =
            e.standalone_question && normalize(e.standalone_question) !== normalize(question)
              ? e.standalone_question
              : undefined;
          patch(reply.id, (m) => ({ ...m, sources: e.sources, standaloneQuestion: rewritten }));
        } else if (e.type === "token") {
          patch(reply.id, (m) => ({ ...m, status: "streaming", content: m.content + e.text }));
        } else if (e.type === "done") {
          patch(reply.id, (m) => ({
            ...m,
            status: e.error ? "error" : "done",
            content: e.answer,
            refused: e.refused,
            metrics: e.metrics,
            error: e.error ? "Something went wrong while answering. Please try again." : undefined,
          }));
        }
      };

      try {
        await streamChat(question, history, onEvent, controller.signal);
      } catch (err) {
        if (controller.signal.aborted) {
          patch(reply.id, (m) => ({ ...m, status: m.content ? "stopped" : "error",
            error: m.content ? undefined : "Stopped." }));
        } else {
          patch(reply.id, (m) => ({ ...m, status: "error", error: friendlyError(err) }));
        }
      } finally {
        // a stream that ended without a "done" event (e.g. server restart)
        patch(reply.id, (m) =>
          m.status === "searching" || m.status === "streaming"
            ? { ...m, status: "error", error: "The answer was interrupted. Please try again." }
            : m,
        );
        abortRef.current = null;
        setBusy(false);
      }
    },
    [busy, messages, patch],
  );

  const stop = () => abortRef.current?.abort();

  const newChat = () => {
    abortRef.current?.abort();
    setMessages([]);
    setSelectedId(null);
    setActiveSource(null);
    setSourcesOpen(false);
  };

  const onCite = useCallback((messageId: string, n: number) => {
    setSelectedId(messageId);
    setActiveSource(n);
    setSourcesOpen(true);
  }, []);

  const onSelect = useCallback((messageId: string) => {
    setSelectedId(messageId);
    setActiveSource(null);
    setSourcesOpen(true);
  }, []);

  const selected = messages.find((m) => m.id === selectedId);
  const suggestions = info?.suggestions ?? [];
  const maxChars = info?.max_question_chars ?? 500;
  const docNames = info?.documents ?? [];
  const noDocs = info !== null && docNames.length === 0;
  const subtitle = !info
    ? "Cited answers from your documents"
    : docNames.length === 1
      ? `Cited answers from ${docNames[0]}`
      : `Cited answers from your ${docNames.length} documents`;

  return (
    <div className={`app${sourcesOpen ? " sources-open" : ""}`}>
      <header className="topbar">
        <div className="brand">
          <svg viewBox="0 0 32 32" width="22" height="22" aria-hidden="true">
            <rect x="4" y="14" width="6" height="14" rx="1.5" />
            <rect x="13" y="8" width="6" height="20" rx="1.5" />
            <rect x="22" y="3" width="6" height="25" rx="1.5" />
          </svg>
          <div>
            <h1>
              Document Assistant
              {info && (
                <span className="build-tag" title={`App version ${info.version}, answering with ${info.chat_model}`}>
                  v{info.version} · {info.chat_model}
                </span>
              )}
            </h1>
            <p>{subtitle}</p>
          </div>
        </div>
        <div className="topbar-actions">
          <button type="button" className="btn btn-ghost" onClick={() => setDocsOpen(true)}>
            {user.demo ? "Demo documents" : "My documents"}
          </button>
          {messages.length > 0 && (
            <button type="button" className="btn btn-ghost" onClick={newChat}>
              New chat
            </button>
          )}
          <a className="btn btn-ghost" href="https://github.com/moosecodes/rag-qa-chatbot" target="_blank" rel="noreferrer noopener">
            Code
          </a>
          {user.demo ? (
            <>
              <span className="user-chip is-demo" title="You're exploring the shared, read-only demo library">
                Demo guest
              </span>
              <a className="btn btn-send" href="/api/auth/login">
                Sign in with Google
              </a>
              <button type="button" className="btn btn-ghost" onClick={onSignOut}>
                Exit demo
              </button>
            </>
          ) : (
            <>
              <span className="user-chip" title={user.name ? `Signed in as ${user.name} (${user.email})` : `Signed in as ${user.email}`}>
                <span className="sr-only">Signed in as </span>
                {user.email}
              </span>
              <button type="button" className="btn btn-ghost" onClick={onSignOut}>
                Sign out
              </button>
            </>
          )}
        </div>
      </header>

      <div className="layout">
        <main className="chat">
          <div className="scroll" ref={scrollRef} onScroll={onScroll}>
            {messages.length === 0 ? (
              <section className="empty">
                {noDocs ? (
                  <>
                    <h2>No documents yet</h2>
                    <p>
                      Upload PDFs, Word documents or spreadsheets (or a ZIP of them) and ask questions about
                      them. Your documents are private to your account.
                    </p>
                    <button type="button" className="btn btn-send" onClick={() => setDocsOpen(true)}>
                      Upload documents
                    </button>
                  </>
                ) : (
                  <>
                    <h2>{user.demo ? "Try it on the demo library" : "Ask anything about your documents"}</h2>
                    <p>
                      {user.demo
                        ? `Ask about the ${docNames.length} sample document${docNames.length === 1 ? "" : "s"}. Every claim is cited, and if the documents don't cover it, the assistant says so. Sign in with Google to use your own files.`
                        : "Answers come only from your documents, with a citation for every claim. If they don't cover it, the assistant says so."}
                    </p>
                    {suggestions.length > 0 && (
                      <ul className="suggestions">
                        {suggestions.map((s) => (
                          <li key={s}>
                            <button type="button" onClick={() => send(s)} disabled={busy}>
                              {s}
                            </button>
                          </li>
                        ))}
                      </ul>
                    )}
                  </>
                )}
              </section>
            ) : (
              <div className="messages" aria-live="polite">
                {messages.map((m) => (
                  <Message
                    key={m.id}
                    message={m}
                    selected={m.id === selectedId}
                    onCite={onCite}
                    onSelect={onSelect}
                  />
                ))}
              </div>
            )}
          </div>

          <div className="composer-wrap">
            {info?.sync_error && (
              <p className="msg-warn" role="status">
                {info.sync_error}
              </p>
            )}
            <Composer
              value={input}
              onChange={setInput}
              onSend={() => send(input)}
              onStop={stop}
              busy={busy}
              maxChars={maxChars}
            />
            <p className="disclaimer">
              Answers are limited to the uploaded documents. Check important details against the source.
            </p>
          </div>
        </main>

        <SourcesPanel message={selected} activeSource={activeSource} onClose={() => setSourcesOpen(false)} />
        <button
          type="button"
          className="scrim"
          aria-label="Close sources"
          tabIndex={sourcesOpen ? 0 : -1}
          onClick={() => setSourcesOpen(false)}
        />
      </div>

      <DocumentsPanel open={docsOpen} onClose={() => setDocsOpen(false)} onChanged={loadInfo} email={user.email} />

    </div>
  );
}
