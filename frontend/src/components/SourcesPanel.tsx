import { useEffect, useRef, useState } from "react";
import { citedSources } from "../citations";
import type { ChatMessage } from "../types";

interface Props {
  message: ChatMessage | undefined;
  activeSource: number | null;
  onClose: () => void;
}

export default function SourcesPanel({ message, activeSource, onClose }: Props) {
  const sources = message?.refused ? [] : (message?.sources ?? []);
  const cited = message ? citedSources(message.content) : [];
  const listRef = useRef<HTMLOListElement>(null);
  const [expanded, setExpanded] = useState<Set<number>>(new Set());

  useEffect(() => setExpanded(new Set()), [message?.id]);

  useEffect(() => {
    if (activeSource === null) return;
    setExpanded((prev) => new Set(prev).add(activeSource));
    const el = listRef.current?.querySelector<HTMLElement>(`[data-source="${activeSource}"]`);
    el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    el?.focus({ preventScroll: true });
  }, [activeSource, message?.id]);

  const toggle = (n: number) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(n)) next.delete(n);
      else next.add(n);
      return next;
    });

  return (
    <aside className="sources" aria-label="Sources">
      <header className="sources-head">
        <h2>Sources</h2>
        <button type="button" className="icon-btn sources-close" onClick={onClose} aria-label="Close sources">
          ✕
        </button>
      </header>

      {sources.length === 0 ? (
        <p className="sources-empty">
          {message?.refused
            ? "No passage in the documents was relevant enough to answer this question."
            : "Passages from the documents used to answer your question will appear here."}
        </p>
      ) : (
        <ol className="source-list" ref={listRef}>
          {sources.map((s) => {
            const isOpen = expanded.has(s.n);
            const isCited = cited.includes(s.n);
            return (
              <li
                key={s.n}
                data-source={s.n}
                tabIndex={-1}
                className={`source${activeSource === s.n ? " is-active" : ""}${isCited ? "" : " is-uncited"}`}
              >
                <div className="source-top">
                  <span className="source-n">{s.n}</span>
                  <div className="source-title">
                    <strong>{s.section || s.document || "Document"}</strong>
                    <span>
                      {[s.section ? s.document : "", s.location ?? (s.pages ? `p. ${s.pages}` : "")]
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                  </div>
                  <span
                    className="match"
                    title={`Cosine similarity ${s.similarity.toFixed(2)}`}
                    aria-label={`Match ${Math.round(s.similarity * 100)}%`}
                  >
                    <span className="match-bar" style={{ width: `${Math.min(100, s.similarity * 140)}%` }} />
                  </span>
                </div>
                <p className={`source-text${isOpen ? " is-open" : ""}`}>{s.text}</p>
                <div className="source-actions">
                  <button type="button" className="link-btn" onClick={() => toggle(s.n)} aria-expanded={isOpen}>
                    {isOpen ? "Show less" : "Show passage"}
                  </button>
                  {!isCited && <span className="tag">not cited</span>}
                </div>
              </li>
            );
          })}
        </ol>
      )}
      <p className="sources-note">Excerpts from the uploaded documents.</p>
    </aside>
  );
}
