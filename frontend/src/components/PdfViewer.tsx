import { useEffect, useRef, useState } from "react";
import { GlobalWorkerOptions, Util, getDocument, type PDFDocumentProxy } from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { matchedItems, pageText, passageWindows, scorePage, searchOrder } from "../pdfMatch";

GlobalWorkerOptions.workerSrc = workerUrl;

interface Props {
  url: string;
  title: string;
  /** The cited passage (our extracted text) to find and highlight. */
  passage: string;
  /** 1-based physical pages recorded at indexing time (may be empty for old indexes). */
  pages: number[];
  /** The printed page label, used as a starting point when `pages` is empty. */
  labelHint: number | null;
  onClose: () => void;
}

type Box = { left: number; top: number; width: number; height: number };

const MAX_SEARCH_PAGES = 600; // fallback search cap for very long documents

export default function PdfViewer({ url, title, passage, pages, labelHint, onClose }: Props) {
  const [doc, setDoc] = useState<PDFDocumentProxy | null>(null);
  const [pageNo, setPageNo] = useState(0);
  const [status, setStatus] = useState("Loading document…");
  const [boxes, setBoxes] = useState<Box[]>([]);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const firstBoxRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // Load the PDF, then find the page that best matches the passage.
  useEffect(() => {
    let cancelled = false;
    const task = getDocument({ url }); // pdf.js 6 needs no eval, so it runs under our strict CSP
    (async () => {
      try {
        const pdf = await task.promise;
        if (cancelled) return;
        setDoc(pdf);
        const windows = passageWindows(passage);
        const candidates = pages.filter((p) => p >= 1 && p <= pdf.numPages);
        const order = candidates.length
          ? candidates
          : searchOrder(pdf.numPages, labelHint).slice(0, MAX_SEARCH_PAGES);
        if (!candidates.length) setStatus("Finding the passage…");
        let best = order[0] ?? 1;
        let bestScore = -1;
        for (const p of order) {
          const content = await (await pdf.getPage(p)).getTextContent();
          if (cancelled) return;
          const score = scorePage(pageText(content.items.map((it) => ("str" in it ? it.str : ""))), windows);
          if (score > bestScore) [best, bestScore] = [p, score];
          // without recorded pages, stop at the first clearly matching page
          if (!candidates.length && score >= Math.min(3, windows.length)) break;
        }
        setStatus(bestScore > 0 ? "" : "Couldn't pinpoint the passage; showing the cited page.");
        setPageNo(best);
      } catch {
        if (!cancelled) setStatus("Couldn't open this PDF.");
      }
    })();
    return () => {
      cancelled = true;
      task.destroy();
    };
  }, [url, passage, pages, labelHint]);

  // Render the current page and compute highlight boxes.
  useEffect(() => {
    if (!doc || !pageNo || !canvasRef.current || !stageRef.current) return;
    let cancelled = false;
    let renderTask: { cancel: () => void } | null = null;
    (async () => {
      const page = await doc.getPage(pageNo);
      const base = page.getViewport({ scale: 1 });
      const width = Math.min(stageRef.current!.clientWidth || 800, 900);
      const viewport = page.getViewport({ scale: width / base.width });
      const ratio = window.devicePixelRatio || 1;
      const canvas = canvasRef.current!;
      canvas.width = Math.floor(viewport.width * ratio);
      canvas.height = Math.floor(viewport.height * ratio);
      canvas.style.width = `${viewport.width}px`;
      canvas.style.height = `${viewport.height}px`;
      const task = page.render({
        canvas,
        viewport,
        transform: ratio !== 1 ? [ratio, 0, 0, ratio, 0, 0] : undefined,
      });
      renderTask = task;
      const content = await page.getTextContent();
      const items = content.items.filter((it) => "str" in it) as {
        str: string;
        transform: number[];
        width: number;
        height: number;
      }[];
      const hits = matchedItems(pageText(items.map((it) => it.str)), passageWindows(passage));
      const next = hits.map((i) => {
        const it = items[i];
        const tx = Util.transform(viewport.transform, it.transform);
        const h = Math.hypot(tx[2], tx[3]) || it.height * viewport.scale;
        return { left: tx[4], top: tx[5] - h, width: it.width * viewport.scale, height: h * 1.15 };
      });
      await task.promise.catch(() => {});
      if (!cancelled) setBoxes(next);
    })().catch(() => !cancelled && setStatus("Couldn't render this page."));
    return () => {
      cancelled = true;
      renderTask?.cancel();
    };
  }, [doc, pageNo, passage]);

  useEffect(() => {
    firstBoxRef.current?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [boxes]);

  const go = (delta: number) => {
    setBoxes([]);
    setPageNo((p) => Math.min(Math.max(1, p + delta), doc?.numPages ?? 1));
  };

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <section className="modal viewer" role="dialog" aria-modal="true" aria-labelledby="viewer-title">
        <header className="modal-head">
          <h2 id="viewer-title" title={title}>
            {title}
          </h2>
          <button ref={closeRef} type="button" className="icon-btn" onClick={onClose} aria-label="Close viewer">
            ✕
          </button>
        </header>
        <div className="viewer-bar">
          <button type="button" className="btn btn-ghost" onClick={() => go(-1)} disabled={!doc || pageNo <= 1}>
            ‹ Prev
          </button>
          <span>{doc && pageNo ? `Page ${pageNo} of ${doc.numPages}` : ""}</span>
          <button
            type="button"
            className="btn btn-ghost"
            onClick={() => go(1)}
            disabled={!doc || pageNo >= (doc?.numPages ?? 0)}
          >
            Next ›
          </button>
          <a className="link-btn viewer-open" href={url} target="_blank" rel="noreferrer noopener">
            Open original
          </a>
        </div>
        {status && <p className="viewer-status">{status}</p>}
        <div className="viewer-stage" ref={stageRef}>
          <div className="viewer-page">
            <canvas ref={canvasRef} />
            {boxes.map((b, i) => (
              <div
                key={i}
                ref={i === 0 ? firstBoxRef : undefined}
                className="viewer-hl"
                style={{ left: b.left, top: b.top, width: b.width, height: b.height }}
              />
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
