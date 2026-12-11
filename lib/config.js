// Where the briefing site lives on the host. The repository root page ("/")
// is a separate landing page; everything else is served under this prefix.
export const BASE = "/ai-feed";
// The long-form section ("AI Deep Dive"). It shares the assets under BASE.
export const DIVE = "/ai-dive";
export const SITE_URL = (process.env.SITE_URL || "https://alexsun07.github.io").replace(/\/$/, "");
