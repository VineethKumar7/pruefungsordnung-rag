// Preview of one cited source: the original PDF page as an image, plus the retrieved text.
// This is where a user checks whether the regulation really says what the answer claims.

import { useEffect, useState } from "react";
import { type Source, pageImageUrl, shortLabel } from "./api";

interface Props {
  source: Source;
  onClose: () => void;
}

/**
 * Show the pages of `source`, starting with its first page.
 * App gives this component a new `key` per source, so React creates it fresh and the page
 * position and error state start over without any reset code.
 */
export function SourcePanel({ source, onClose }: Props) {
  // Position in source.page_numbers (not the page number itself).
  const [index, setIndex] = useState(0);
  // The page whose image failed. Storing the page means changing pages clears the error.
  const [failedPage, setFailedPage] = useState<number | null>(null);
  const pages = source.page_numbers;
  const page = pages[index];

  // Escape closes the panel. The returned function removes the listener on unmount.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <aside className="panel" aria-label="Quellenvorschau">
      <header className="panel-header">
        <div>
          <h2>{shortLabel(source)}</h2>
          <p>{source.doc_title ?? source.doc_id}</p>
        </div>
        <button type="button" onClick={onClose} aria-label="Vorschau schließen">
          ✕
        </button>
      </header>

      {/* Page buttons only if the section runs over several pages. */}
      {pages.length > 1 && (
        <nav className="pager" aria-label="Seiten">
          <button type="button" disabled={index === 0} onClick={() => setIndex(index - 1)}>
            Zurück
          </button>
          <span>
            Seite {page} ({index + 1} von {pages.length})
          </span>
          <button
            type="button"
            disabled={index === pages.length - 1}
            onClick={() => setIndex(index + 1)}
          >
            Weiter
          </button>
        </nav>
      )}

      {page !== undefined &&
        (failedPage === page ? (
          // E.g. the PDF was not downloaded on this server. The text below still helps.
          <p className="warning">Für diese Seite gibt es keine Vorschau.</p>
        ) : (
          <img
            key={page} // New element per page, so the old page is not shown while loading.
            className="page"
            src={pageImageUrl(source.doc_id, page)}
            alt={`Seite ${page} aus ${source.doc_title ?? source.doc_id}`}
            onError={() => setFailedPage(page)}
          />
        ))}

      {source.pdf_url && (
        // "#page=" makes the browser's PDF viewer open the right page.
        // noreferrer: do not tell the target site where the user came from.
        <a href={`${source.pdf_url}#page=${page ?? 1}`} target="_blank" rel="noreferrer">
          Offizielles PDF öffnen
        </a>
      )}

      {/* The exact text the model saw. Collapsed, because the page image is the original. */}
      <details>
        <summary>Gefundener Text</summary>
        <p className="chunk-text">{source.text}</p>
      </details>
    </aside>
  );
}
