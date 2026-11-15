export const CITE_PREFIX = "#cite-";

/**
 * Turn bare citation markers like "[2]" into markdown links "[2](#cite-2)" so the
 * markdown renderer can show them as clickable chips. Existing markdown links
 * ("[text](url)") and markers inside code are left alone.
 */
export function linkCitations(markdown: string, maxSource: number): string {
  const parts = markdown.split(/(```[\s\S]*?```|`[^`\n]*`)/g);
  return parts
    .map((part, i) =>
      i % 2 === 1
        ? part // code span / block
        : part.replace(/\[(\d{1,2})\](?!\()/g, (match, n: string) => {
            const num = Number(n);
            return num >= 1 && num <= maxSource ? `[${num}](${CITE_PREFIX}${num})` : match;
          }),
    )
    .join("");
}

export function citationNumber(href: string | undefined): number | null {
  if (!href?.startsWith(CITE_PREFIX)) return null;
  const n = Number(href.slice(CITE_PREFIX.length));
  return Number.isInteger(n) ? n : null;
}

/** Source numbers actually cited in an answer, in first-use order. */
export function citedSources(markdown: string): number[] {
  const seen: number[] = [];
  for (const m of markdown.matchAll(/\[(\d{1,2})\](?!\()/g)) {
    const n = Number(m[1]);
    if (!seen.includes(n)) seen.push(n);
  }
  return seen;
}
