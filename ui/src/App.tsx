// The app: holds all state (chat turns, input, open source) and lays out chat and preview.
// Data flow: question -> api.ask -> turn in the list -> AnswerView -> click -> SourcePanel.

import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { AnswerView } from "./AnswerView";
import { ApiError, type AskResponse, type Source, ask } from "./api";
import { SourcePanel } from "./SourcePanel";

/** One question with its outcome. Neither response nor error means: still waiting. */
interface Turn {
  id: number;
  question: string;
  response?: AskResponse;
  error?: string;
}

// Shown on the empty page, so a visitor can try the app with one click.
const EXAMPLES = [
  "Wie oft kann ich eine Prüfung wiederholen?",
  "Wie lange habe ich Zeit für die Bachelorarbeit?",
  "Was passiert, wenn ich bei einer Prüfung täusche?",
];

/** The whole page. Takes no props; the chat lives in memory and is gone after a reload. */
export function App() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [selected, setSelected] = useState<Source | null>(null);
  const endRef = useRef<HTMLDivElement>(null); // Marks the bottom of the chat.

  // Derived from the turns instead of a second state that could get out of step with them.
  const loading = turns.some((turn) => !turn.response && !turn.error);

  // Keep the newest message in view, both when a question is sent and when its answer arrives.
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [turns]);

  // Stable function, so SourcePanel does not re-register its key listener on every render.
  const closePanel = useCallback(() => setSelected(null), []);

  /** Add the question to the chat, ask the API and store the answer or error in that turn. */
  async function send(text: string) {
    const question = text.trim();
    // One question at a time: a local LLM would only queue the second one anyway.
    if (!question || loading) return;
    const id = turns.length; // Turns are only ever appended, so the length is a unique id.
    setTurns((old) => [...old, { id, question }]);
    setInput("");
    let result: Partial<Turn>;
    try {
      result = { response: await ask(question) };
    } catch (error) {
      // ApiError texts are written for users; anything else is a bug, so stay generic.
      result = { error: error instanceof ApiError ? error.message : "Unerwarteter Fehler." };
    }
    // Function form: works on the current list, not on the one from before the request.
    setTurns((old) => old.map((turn) => (turn.id === id ? { ...turn, ...result } : turn)));
  }

  /** Form submit (Enter or button). preventDefault stops the browser from reloading the page. */
  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void send(input); // send() handles its own errors, so nothing is awaited here.
  }

  return (
    <div className={selected ? "layout with-panel" : "layout"}>
      <main className="chat">
        <header>
          <h1>Prüfungsordnung fragen</h1>
          <p>
            Antworten aus Prüfungsordnungen der Universität Koblenz, mit Paragraf und Seite. Keine
            Rechtsberatung: Es gilt das Original.
          </p>
        </header>

        {/* role="log" + aria-live: screen readers announce new answers. */}
        <div className="turns" role="log" aria-live="polite">
          {turns.length === 0 && (
            <div className="examples">
              {EXAMPLES.map((example) => (
                <button key={example} type="button" onClick={() => void send(example)}>
                  {example}
                </button>
              ))}
            </div>
          )}
          {turns.map((turn) => (
            <article key={turn.id}>
              <p className="question">{turn.question}</p>
              {turn.response && (
                <AnswerView response={turn.response} selected={selected} onSelect={setSelected} />
              )}
              {turn.error && (
                <p className="error" role="alert">
                  {turn.error}
                </p>
              )}
              {!turn.response && !turn.error && <p className="pending">Suche in den Ordnungen …</p>}
            </article>
          ))}
          <div ref={endRef} />
        </div>

        <form onSubmit={onSubmit}>
          <input
            value={input}
            onChange={(event) => setInput(event.target.value)}
            aria-label="Frage"
            placeholder="Frage zur Prüfungsordnung"
            autoFocus
          />
          <button type="submit" disabled={loading || !input.trim()}>
            Fragen
          </button>
        </form>
        {/* The API has no chat memory, so tell users that "and in the Master?" will not work. */}
        <p className="hint">Jede Frage wird einzeln beantwortet, ohne Bezug auf die vorherige.</p>
      </main>

      {/* The key changes with the source, which resets the panel's page position. */}
      {selected && (
        <SourcePanel
          key={`${selected.doc_id}-${selected.number}-${selected.text}`}
          source={selected}
          onClose={closePanel}
        />
      )}
    </div>
  );
}
