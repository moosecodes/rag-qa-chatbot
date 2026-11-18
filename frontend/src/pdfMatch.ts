/**
 * Locating a cited passage inside a PDF page's text, independent of pdf.js so it can be
 * unit-tested. The passage text comes from our own extraction (pypdf, cleaned), so it never
 * matches the PDF's text items character for character: both sides are normalized to
 * lowercase words, and the passage is matched as overlapping windows of a few words.
 */

const WINDOW = 6; // words per window: long enough to be specific, short enough to survive wraps

export function normalize(s: string): string {
  return s
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

/** Overlapping word windows of the passage (deduplicated). */
export function passageWindows(passage: string, size = WINDOW): string[] {
  const words = normalize(passage).split(" ").filter(Boolean);
  if (words.length === 0) return [];
  if (words.length <= size) return [words.join(" ")];
  const out = new Set<string>();
  for (let i = 0; i + size <= words.length; i += Math.max(1, Math.floor(size / 2))) {
    out.add(words.slice(i, i + size).join(" "));
  }
  return [...out];
}

export interface PageText {
  /** Normalized page text: item texts joined by single spaces. */
  text: string;
  /** For each text item, its [start, end) range in `text` (empty items get [n, n)). */
  ranges: [number, number][];
}

export function pageText(items: string[]): PageText {
  let text = "";
  const ranges: [number, number][] = [];
  for (const raw of items) {
    const t = normalize(raw);
    if (!t) {
      ranges.push([text.length, text.length]);
      continue;
    }
    if (text) text += " ";
    const start = text.length;
    text += t;
    ranges.push([start, text.length]);
  }
  return { text, ranges };
}

/** How many passage windows occur on the page: used to pick the best page. */
export function scorePage(page: PageText, windows: string[]): number {
  let hits = 0;
  for (const w of windows) if (page.text.includes(w)) hits++;
  return hits;
}

/** Indexes of the text items covered by any matching window (the highlight). */
export function matchedItems(page: PageText, windows: string[]): number[] {
  const covered: [number, number][] = [];
  for (const w of windows) {
    let from = 0;
    for (;;) {
      const at = page.text.indexOf(w, from);
      if (at < 0) break;
      covered.push([at, at + w.length]);
      from = at + 1;
    }
  }
  if (covered.length === 0) return [];
  const out: number[] = [];
  page.ranges.forEach(([s, e], i) => {
    if (e > s && covered.some(([cs, ce]) => s < ce && e > cs)) out.push(i);
  });
  return out;
}

/**
 * Order in which to search pages when the index has no physical page numbers (documents
 * indexed before they were recorded): pages near the printed label first, then the rest.
 */
export function searchOrder(numPages: number, labelHint: number | null): number[] {
  const all = Array.from({ length: numPages }, (_, i) => i + 1);
  if (!labelHint || labelHint < 1) return all;
  const centre = Math.min(labelHint, numPages);
  return all.sort((a, b) => Math.abs(a - centre) - Math.abs(b - centre) || a - b);
}
