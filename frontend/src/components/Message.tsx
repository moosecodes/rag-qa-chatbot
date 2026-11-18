import { memo, useMemo } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { citationNumber, linkCitations } from "../citations";
import type { ChatMessage } from "../types";

interface Props {
  message: ChatMessage;
  selected: boolean;
  onCite: (messageId: string, n: number) => void;
  onSelect: (messageId: string) => void;
}

function MessageView({ message, selected, onCite, onSelect }: Props) {
  const sourceCount = message.sources?.length ?? 0;
  const markdown = useMemo(
    () => linkCitations(message.content, sourceCount),
    [message.content, sourceCount],
  );

  const components = useMemo<Components>(
    () => ({
      a({ href, children }) {
        const n = citationNumber(href);
        if (n !== null) {
          return (
            <button
              type="button"
              className="cite"
              onClick={() => onCite(message.id, n)}
              aria-label={`Show source ${n}`}
              title={message.sources?.[n - 1]?.citation}
            >
              {n}
            </button>
          );
        }
        return (
          <a href={href} target="_blank" rel="noreferrer noopener">
            {children}
          </a>
        );
      },
    }),
    [message.id, message.sources, onCite],
  );

  if (message.role === "user") {
    return (
      <div className="msg msg-user">
        <div className="bubble">{message.content}</div>
      </div>
    );
  }

  const { status, metrics, refused, error, standaloneQuestion } = message;
  const searching = status === "searching";

  return (
    <article
      className={`msg msg-assistant${refused ? " is-refused" : ""}${selected ? " is-selected" : ""}`}
      aria-busy={status === "searching" || status === "streaming"}
    >
      <div className="avatar" aria-hidden="true">
        <svg viewBox="0 0 32 32" width="18" height="18">
          <rect x="4" y="14" width="6" height="14" rx="1.5" />
          <rect x="13" y="8" width="6" height="20" rx="1.5" />
          <rect x="22" y="3" width="6" height="25" rx="1.5" />
        </svg>
      </div>
      <div className="msg-body">
        {searching ? (
          <p className="status">
            <span className="dots" aria-hidden="true">
              <i />
              <i />
              <i />
            </span>
            Searching the documents…
          </p>
        ) : (
          <div className="prose">
            <Markdown remarkPlugins={[remarkGfm]} components={components}>
              {markdown}
            </Markdown>
            {status === "streaming" && <span className="caret" aria-hidden="true" />}
          </div>
        )}

        {error && <p className="msg-error">{error}</p>}

        {status === "done" || status === "stopped" ? (
          <footer className="msg-meta">
            {sourceCount > 0 && !refused && (
              <button type="button" className="meta-btn" onClick={() => onSelect(message.id)}>
                {sourceCount} source{sourceCount === 1 ? "" : "s"}
              </button>
            )}
            {status === "stopped" && <span>Stopped</span>}
            {metrics?.latency_s !== undefined && <span>{metrics.latency_s.toFixed(1)}s</span>}
            {/* only set by App when a follow-up was rewritten into a different query */}
            {standaloneQuestion && (
              <span className="rewrite" title="Your follow-up was rewritten into this search query">
                Searched: “{standaloneQuestion}”
              </span>
            )}
          </footer>
        ) : null}
      </div>
    </article>
  );
}

export default memo(MessageView);
