import js from "@eslint/js";
import globals from "globals";

export default [
  js.configs.recommended,
  {
    rules: {
      // Destructuring with a rest sibling is how the controls drop a key.
      "no-unused-vars": ["error", {ignoreRestSiblings: true}],
    },
  },
  {
    // FigPack loads the controls as a classic <script>, not a module.
    files: ["src/spyglass/spikesorting/v2/_review/controls.js"],
    languageOptions: {
      sourceType: "script",
      // `module` exists only under Node; the export guard checks for it.
      globals: {...globals.browser, module: "readonly"},
    },
  },
  {
    files: ["tests/**/*.test.js"],
    languageOptions: {sourceType: "commonjs", globals: globals.node},
  },
];
