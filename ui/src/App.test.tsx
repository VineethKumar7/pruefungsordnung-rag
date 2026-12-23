// Component tests: use the app like a user (type, click, read) against a fake fetch.
// They cover the UI only; the JSON shape itself is tested in tests/test_api.py.

import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";
import { App } from "./App";
import { type AskResponse, type Source, shortLabel } from "./api";

/** Build a source; each test overrides only the fields it is about. */
function makeSource(overrides: Partial<Source> = {}): Source {
  return {
    number: 1,
    citation: "[po_a: § 20, S. 14-15]",
    doc_id: "po_a",
    doc_title: "Bachelor-PO",
    pdf_url: "https://example.org/a.pdf",
    section_numbers: ["20"],
    page_numbers: [14, 15],
    section_title: "Wiederholung",
    score: 0.9,
    cited: true,
    text: "Volltext von § 20",
    ...overrides,
  };
}

// Two retrieved sources, of which the answer cites only the first.
const ANSWER: AskResponse = {
  answer: "Zweimal [po_a: § 20, S. 14-15].",
  parts: [
    { text: "Zweimal ", source: null },
    { text: "[po_a: § 20, S. 14-15]", source: 1 },
    { text: ".", source: null },
  ],
  sources: [makeSource(), makeSource({ number: 2, section_numbers: ["99"], cited: false })],
  model: "fake",
};

/** Replace fetch by one that always returns `body` with `status`. Returns the mock. */
function stubFetch(body: unknown, status = 200) {
  const mock = vi.fn(async () => new Response(JSON.stringify(body), { status }));
  vi.stubGlobal("fetch", mock);
  return mock;
}

/** Render the app, ask one question and return the simulated user. */
async function askQuestion() {
  const user = userEvent.setup();
  render(<App />);
  await user.type(screen.getByLabelText("Frage"), "Wie oft?{Enter}");
  return user;
}

test("sends the question and shows only cited sources", async () => {
  const fetchMock = stubFetch(ANSWER);
  await askQuestion();
  expect(await screen.findByRole("button", { name: "§ 20, S. 14-15" })).toBeInTheDocument();
  expect(fetchMock).toHaveBeenCalledExactlyOnceWith(
    "/ask",
    expect.objectContaining({ method: "POST", body: '{"question":"Wie oft?"}' }),
  );
  expect(screen.queryByText(/§ 99/)).not.toBeInTheDocument();
});

test("a citation opens its page; paging, PDF link and Escape work", async () => {
  stubFetch(ANSWER);
  const user = await askQuestion();
  await user.click(await screen.findByRole("button", { name: "§ 20, S. 14-15" }));
  expect(screen.getByRole("img")).toHaveAttribute("src", "/documents/po_a/pages/14");

  await user.click(screen.getByRole("button", { name: "Weiter" }));
  expect(screen.getByRole("img")).toHaveAttribute("src", "/documents/po_a/pages/15");
  expect(screen.getByRole("button", { name: "Weiter" })).toBeDisabled(); // Last page.
  expect(screen.getByRole("link")).toHaveAttribute("href", "https://example.org/a.pdf#page=15");

  await user.keyboard("{Escape}");
  expect(screen.queryByRole("complementary")).not.toBeInTheDocument(); // Role of <aside>.
});

test("a missing page image is explained and the text stays available", async () => {
  stubFetch(ANSWER);
  const user = await askQuestion();
  await user.click(await screen.findByRole("button", { name: "§ 20, S. 14-15" }));
  fireEvent.error(screen.getByRole("img")); // jsdom never loads images, so fire it by hand.
  expect(screen.getByText(/keine Vorschau/)).toBeInTheDocument();
  expect(screen.getByText("Volltext von § 20")).toBeInTheDocument();
});

test("API errors appear in the chat and the next question works", async () => {
  stubFetch({ detail: "internal" }, 503);
  const user = await askQuestion();
  expect(await screen.findByRole("alert")).toHaveTextContent("Läuft die Datenbank?");
  stubFetch(ANSWER);
  await user.type(screen.getByLabelText("Frage"), "Nochmal?{Enter}");
  expect(await screen.findByRole("button", { name: "§ 20, S. 14-15" })).toBeInTheDocument();
});

test("a second question is blocked while the first one is running", async () => {
  const fetchMock = vi.fn(() => new Promise<Response>(() => undefined)); // Never answers.
  vi.stubGlobal("fetch", fetchMock);
  const user = await askQuestion();
  expect(screen.getByText(/Suche in den Ordnungen/)).toBeInTheDocument();
  await user.type(screen.getByLabelText("Frage"), "Zweite{Enter}");
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

test("HTML in an answer is shown as text, and a missing citation is flagged", async () => {
  const html = "<img src=x onerror=alert(1)>";
  stubFetch({ ...ANSWER, parts: [{ text: html, source: null }], sources: [] });
  await askQuestion();
  expect(await screen.findByText(html)).toBeInTheDocument();
  expect(screen.queryByRole("img")).not.toBeInTheDocument();
  expect(screen.getByText(/nennt keine Quelle/)).toBeInTheDocument();
});

test.each([
  [["20"], [14], "§ 20, S. 14"],
  [["3", "4"], [5, 6], "§§ 3, 4, S. 5-6"],
  [[], [1], "S. 1"], // Preamble without a §.
])("shortLabel(%j, %j) is %s", (section_numbers, page_numbers, label) => {
  expect(shortLabel(makeSource({ section_numbers, page_numbers }))).toBe(label);
});
