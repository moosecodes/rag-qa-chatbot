import type { JobFile } from "./types";

/** What to show for one file of an upload that is being indexed. */
export function jobFileLabel(f: JobFile): string {
  if (f.state === "queued") return "Waiting…";
  if (f.state === "done") return "Done";
  if (!f.total) return "Reading the document…";
  return `Embedding ${f.done.toLocaleString("en-US")} / ${f.total.toLocaleString("en-US")} chunks`;
}

/** 0–1 progress for the bar, or null for an indeterminate (still reading) bar. */
export function jobFileFraction(f: JobFile): number | null {
  if (f.state === "done") return 1;
  if (f.state === "queued" || !f.total) return null;
  return Math.min(1, f.done / f.total);
}
