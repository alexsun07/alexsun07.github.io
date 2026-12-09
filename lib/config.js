// Where the briefing site lives on the host. The repository root page ("/")
// is a separate landing page; everything else is served under this prefix.
export const BASE = "/ai-feed";
export const SITE_URL = (process.env.SITE_URL || "https://alexsun07.github.io").replace(/\/$/, "");
