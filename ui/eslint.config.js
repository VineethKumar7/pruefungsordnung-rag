// ESLint: finds likely bugs that the type checker does not see.

import js from "@eslint/js"; // Base rules.
import reactHooks from "eslint-plugin-react-hooks"; // Rules of hooks, effect dependencies.
import tseslint from "typescript-eslint"; // Lets ESLint read TypeScript.

export default tseslint.config(
  { ignores: ["dist"] }, // Generated bundle.
  js.configs.recommended,
  ...tseslint.configs.strict,
  reactHooks.configs.flat.recommended,
);
