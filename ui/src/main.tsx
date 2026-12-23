// Browser entry point: mounts <App> into index.html. No logic here.

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css"; // Vite bundles the stylesheet with the script.

const root = document.getElementById("root");
// getElementById can return null; fail with a clear message instead of a blank page.
if (!root) throw new Error("index.html has no #root element");

// StrictMode runs effects twice in development, which exposes missing cleanup code.
createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
