// One answer in the chat: the text with clickable citations, then the list of cited sources.
// Used by App.tsx; clicking a citation tells App which source the preview panel should show.

import { type AskResponse, type Source, shortLabel } from "./api";

interface Props {
  response: AskResponse;
  selected: Source | null; // Source that is open in the preview, for highlighting.
  onSelect: (source: Source) => void;
}

/**
 * Render an answer.
 * The API already split it into parts, so nothing here parses "[...]" out of text. The parts are
 * rendered as text nodes, never as HTML, so markup in an LLM answer cannot run as code.
 */
export function AnswerView({ response, selected, onSelect }: Props) {
  // Look up sources by their number instead of relying on their position in the list.
  const byNumber = new Map(response.sources.map((source) => [source.number, source]));
  const cited = response.sources.filter((source) => source.cited);

  return (
    <div className="answer">
      <p className="answer-text">
        {response.parts.map((part, index) => {
          const source = part.source === null ? undefined : byNumber.get(part.source);
          // Plain text, or a citation without a matching source: show the text only.
          // The index is a safe key because an answer never changes after it arrived.
          if (!source) return <span key={index}>{part.text}</span>;
          return (
            // A real <button>, so it works with keyboard and screen reader for free.
            <button
              key={index}
              type="button"
              className="citation"
              aria-pressed={source === selected}
              title={source.doc_title ?? source.doc_id}
              onClick={() => onSelect(source)}
            >
              {shortLabel(source)}
            </button>
          );
        })}
      </p>
      {/* The chips are short, so this list says which document each one belongs to. */}
      {cited.length > 0 && (
        <ul className="sources" aria-label="Zitierte Quellen">
          {cited.map((source) => (
            <li key={source.number}>
              <button type="button" className="source-link" onClick={() => onSelect(source)}>
                {source.doc_title ?? source.doc_id}: {shortLabel(source)}
                {source.section_title && ` (${source.section_title})`}
              </button>
            </li>
          ))}
        </ul>
      )}
      {/* An answer without any citation is exactly the one a reader should not trust. */}
      {cited.length === 0 && response.model !== null && (
        <p className="warning">Diese Antwort nennt keine Quelle. Bitte selbst nachprüfen.</p>
      )}
    </div>
  );
}
