import ts from "typescript-eslint";
import hooks from "eslint-plugin-react-hooks";
export default [
  ...ts.configs.recommended,
  {
    files: ["src/**/*.{ts,tsx}"],
    plugins: { hooks },
    rules: {
      "hooks/rules-of-hooks": "error",
      "hooks/exhaustive-deps": "error",
    },
  },
];
