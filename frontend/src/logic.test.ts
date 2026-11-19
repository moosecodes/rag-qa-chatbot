import { describe, expect, it } from "vitest";
import { toHistory } from "./api";
import { matchedItems, normalize, pageText, passageWindows, scorePage, searchOrder } from "./pdfMatch";
import { citationNumber, citedSources, linkCitations } from "./citations";
import { SSEParser } from "./sse";
import { jobFileFraction, jobFileLabel } from "./jobs";
import type { ChatMessage } from "./types";

describe("SSEParser", () => {
  it("handles events split across network chunks", () => {
    const p = new SSEParser();
    const wire =
      'event: token\ndata: {"type":"token","text":"Hel"}\n\n' +
      'event: token\ndata: {"type":"token","text":"lo"}\n\n';
    const out = [...p.push(wire.slice(0, 20)), ...p.push(wire.slice(20, 55)), ...p.push(wire.slice(55))];
    expect(out).toEqual([
      { type: "token", text: "Hel" },
      { type: "token", text: "lo" },
    ]);
  });

  it("normalizes CRLF line endings", () => {
    const p = new SSEParser();
    expect(p.push('data: {"type":"token","text":"x"}\r\n\r\n')).toEqual([{ type: "token", text: "x" }]);
  });
});

describe("citations", () => {
  it("links valid markers only", () => {
    expect(linkCitations("Refresh daily [1][2]. See [9].", 5)).toBe(
      "Refresh daily [1](#cite-1)[2](#cite-2). See [9].",
    );
  });

  it("leaves markdown links and code alone", () => {
    const md = "A [link](http://x) and `arr[1]` and\n```\nx[2]\n```\nok [2]";
    expect(linkCitations(md, 5)).toBe(
      "A [link](http://x) and `arr[1]` and\n```\nx[2]\n```\nok [2](#cite-2)",
    );
  });

  it("parses hrefs and collects cited numbers", () => {
    expect(citationNumber("#cite-3")).toBe(3);
    expect(citationNumber("https://example.com")).toBeNull();
    expect(citedSources("a [2] b [1] c [2]")).toEqual([2, 1]);
  });
});

describe("toHistory", () => {
  it("drops failed exchanges as pairs and keeps the last 3 turns", () => {
    const msgs: ChatMessage[] = [];
    for (let i = 0; i < 5; i++) {
      msgs.push({ id: `u${i}`, role: "user", content: `q${i}` });
      msgs.push({ id: `a${i}`, role: "assistant", content: `a${i}`, status: i === 4 ? "error" : "done", error: i === 4 ? "x" : undefined });
    }
    // q4/a4 failed -> the whole pair is dropped; the last 3 good turns remain
    expect(toHistory(msgs).map((m) => m.content)).toEqual(["q1", "a1", "q2", "a2", "q3", "a3"]);
  });

  it("ignores an in-flight question with no answer yet", () => {
    const msgs: ChatMessage[] = [
      { id: "1", role: "user", content: "q" },
      { id: "2", role: "assistant", content: "a", status: "done" },
      { id: "3", role: "user", content: "pending" },
    ];
    expect(toHistory(msgs)).toEqual([
      { role: "user", content: "q" },
      { role: "assistant", content: "a" },
    ]);
  });
});

describe("pdfMatch", () => {
  const passage =
    "The Personal Gateway connects the Power BI cloud service to data on a local PC, " +
    "so reports refresh without uploading files by hand.";

  it("normalizes punctuation, case and accents", () => {
    expect(normalize("  Café — Power-BI's   gateway! ")).toBe("cafe power bi s gateway");
  });

  it("matches across line breaks and picks the right items", () => {
    const items = ["Chapter 6", "The Personal Gateway connects the Power", "BI cloud service to data on a",
      "local PC, so reports refresh without", "uploading files by hand.", "Unrelated footer text here"];
    const page = pageText(items);
    const windows = passageWindows(passage);
    expect(scorePage(page, windows)).toBeGreaterThan(3);
    expect(matchedItems(page, windows)).toEqual([1, 2, 3, 4]);
    expect(scorePage(pageText(["Something else entirely"]), windows)).toBe(0);
  });

  it("searches pages nearest the printed label first", () => {
    expect(searchOrder(6, 4)).toEqual([4, 3, 5, 2, 6, 1]);
    expect(searchOrder(3, null)).toEqual([1, 2, 3]);
    expect(searchOrder(3, 99)[0]).toBe(3);
  });
});


describe("upload progress labels", () => {
  const f = (state: "queued" | "indexing" | "done", done = 0, total = 0) =>
    ({ name: "a.pdf", state, current: "a.pdf", done, total });
  it("describes each stage", () => {
    expect(jobFileLabel(f("queued"))).toBe("Waiting…");
    expect(jobFileLabel(f("indexing"))).toBe("Reading the document…");
    expect(jobFileLabel(f("indexing", 1200, 4000))).toBe("Embedding 1,200 / 4,000 chunks");
    expect(jobFileLabel(f("done", 4000, 4000))).toBe("Done");
  });
  it("is indeterminate until the chunk count is known", () => {
    expect(jobFileFraction(f("indexing"))).toBeNull();
    expect(jobFileFraction(f("indexing", 50, 200))).toBe(0.25);
    expect(jobFileFraction(f("done"))).toBe(1);
  });
});
