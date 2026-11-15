import { useEffect, useRef, type FormEvent, type KeyboardEvent } from "react";

interface Props {
  value: string;
  onChange: (v: string) => void;
  onSend: () => void;
  onStop: () => void;
  busy: boolean;
  maxChars: number;
}

export default function Composer({ value, onChange, onSend, onStop, busy, maxChars }: Props) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const over = value.length > maxChars;
  const canSend = value.trim().length > 0 && !over && !busy;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  useEffect(() => {
    if (!busy) ref.current?.focus();
  }, [busy]);

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (canSend) onSend();
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <form className="composer" onSubmit={submit}>
      <label htmlFor="question" className="sr-only">
        Ask a question about Power BI
      </label>
      <textarea
        id="question"
        ref={ref}
        rows={1}
        value={value}
        placeholder="Ask about dashboards, data refresh, DAX, sharing…"
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={onKeyDown}
        aria-invalid={over}
        aria-describedby="composer-hint"
      />
      <div className="composer-row">
        <span id="composer-hint" className={`hint${over ? " is-over" : ""}`}>
          {value.length > maxChars * 0.8 ? `${value.length}/${maxChars}` : "Enter to send · Shift+Enter for a new line"}
        </span>
        {busy ? (
          <button type="button" className="btn btn-stop" onClick={onStop}>
            <span className="stop-square" aria-hidden="true" /> Stop
          </button>
        ) : (
          <button type="submit" className="btn btn-send" disabled={!canSend}>
            Send
          </button>
        )}
      </div>
    </form>
  );
}
