// Test setup, loaded by Vitest before every test file (see vite.config.ts).

import "@testing-library/jest-dom/vitest"; // Matchers such as toBeInTheDocument().
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// jsdom does not implement scrolling, but the chat calls it after each message.
Element.prototype.scrollIntoView = vi.fn();

// Remove the rendered page and the fake fetch, so that tests cannot influence each other.
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
