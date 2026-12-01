// Build-time settings (spec §5.6), set by .github/workflows/pages.yml. Both are optional: without
// VITE_GAMES_URL the demo records nothing and hides "Save my games".
interface ImportMetaEnv {
  readonly VITE_GAMES_URL?: string; // the collector's POST /games
  readonly VITE_COMMIT?: string; // the git commit the site was built from
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
