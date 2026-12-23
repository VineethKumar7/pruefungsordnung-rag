// API client: the only file that knows the backend's URLs and JSON shapes.
// The types mirror the Pydantic models in src/po_rag/api/app.py and must change with them.

/** One piece of an answer: plain text (source = null) or a citation of source number `source`. */
export interface AnswerPart {
  text: string;
  source: number | null;
}

/** One retrieved section of a regulation. `cited` says whether the answer refers to it. */
export interface Source {
  number: number;
  citation: string;
  doc_id: string;
  doc_title: string | null; // null: the document is not in data/sources.csv.
  pdf_url: string | null; // Official PDF on the university website.
  section_numbers: string[];
  page_numbers: number[]; // 1-based pages the section spans.
  section_title: string | null;
  score: number;
  cited: boolean;
  text: string;
}

/** Response of POST /ask. */
export interface AskResponse {
  answer: string;
  parts: AnswerPart[];
  sources: Source[];
  model: string | null; // null: nothing was retrieved, so no LLM was called.
}

/** Failed request with a German message that can be shown to the user as is. */
export class ApiError extends Error {}

/**
 * Turn an HTTP status into a message for the user.
 * The API's own `detail` texts are for developers (English), so they are not shown.
 */
function messageFor(status: number): string {
  if (status === 422) return "Diese Frage kann nicht verarbeitet werden. Ist sie zu lang?";
  if (status === 502) return "Das Sprachmodell antwortet nicht. Läuft Ollama?";
  if (status === 503) return "Die Suche ist gerade nicht verfügbar. Läuft die Datenbank?";
  return `Unerwarteter Fehler (HTTP ${status}).`;
}

/**
 * Send one question to POST /ask and return the answer with its sources.
 * Throws ApiError if the server is unreachable or answers with an error status.
 * The JSON is trusted without a runtime check: UI and API ship together from one repo.
 */
export async function ask(question: string): Promise<AskResponse> {
  let response: Response;
  try {
    response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
  } catch {
    // fetch only rejects on network problems, never on 4xx/5xx.
    throw new ApiError("Der Server ist nicht erreichbar.");
  }
  if (!response.ok) throw new ApiError(messageFor(response.status));
  return (await response.json()) as AskResponse;
}

/** URL of the rendered page image. Encoded, so an odd doc_id cannot change the path. */
export function pageImageUrl(docId: string, page: number): string {
  return `/documents/${encodeURIComponent(docId)}/pages/${page}`;
}

/** Short label of a source: "§ 20, S. 14-15". The document name is shown separately. */
export function shortLabel(source: Source): string {
  const first = source.page_numbers[0];
  const last = source.page_numbers.at(-1);
  const pages = first === last ? `S. ${first}` : `S. ${first}-${last}`;
  // Text before the first paragraph (e.g. a preamble) has no § number.
  if (source.section_numbers.length === 0) return pages;
  const sign = source.section_numbers.length > 1 ? "§§" : "§"; // German plural of §.
  return `${sign} ${source.section_numbers.join(", ")}, ${pages}`;
}
