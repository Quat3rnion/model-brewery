import js from '@eslint/js';
import svelte from 'eslint-plugin-svelte';
import globals from 'globals';
import ts from 'typescript-eslint';
import svelteConfig from './svelte.config.js';

export default ts.config(
  {
    ignores: ['dist/', 'node_modules/', 'src/lib/contract.gen.ts'],
  },
  js.configs.recommended,
  ...ts.configs.recommended,
  ...svelte.configs.recommended,
  {
    languageOptions: {
      globals: {
        ...globals.browser,
        ...globals.node,
      },
    },
  },
  {
    files: ['**/*.svelte', '**/*.svelte.ts', '**/*.svelte.js'],
    languageOptions: {
      parserOptions: {
        projectService: false,
        extraFileExtensions: ['.svelte'],
        parser: ts.parser,
        svelteConfig,
      },
    },
  },
  {
    rules: {
      '@typescript-eslint/no-unused-vars': [
        'error',
        {
          argsIgnorePattern: '^_',
          varsIgnorePattern: '^_',
          caughtErrorsIgnorePattern: '^_',
          ignoreRestSiblings: true,
        },
      ],
      'no-unused-vars': 'off',
      // Intentional control-character sanitization regexes (e.g. [\x00-\x1f]).
      'no-control-regex': 'off',
      // Ephemeral local Map/Set/Date instances inside helpers are intentionally non-reactive.
      'svelte/prefer-svelte-reactivity': 'off',
      // Static display lists do not always need keyed reconciliation; invalid keys stay errors.
      'svelte/require-each-key': 'off',
      // Explicit string mustaches are used for intentional whitespace/punctuation separation.
      'svelte/no-useless-mustaches': 'off',
    },
  },
  {
    files: ['tests/**/*.mjs'],
    rules: {
      // Playwright fixture definitions use ({}, use) when no built-in fixture is needed.
      'no-empty-pattern': 'off',
    },
  },
);
