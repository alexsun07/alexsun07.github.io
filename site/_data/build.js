import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

// Short content hash used to bust caches of the theme assets.
export default function () {
  const hash = crypto.createHash("sha1");
  for (const dir of ["site/assets/css", "site/assets/js"]) {
    for (const file of fs.readdirSync(dir).sort()) hash.update(fs.readFileSync(path.join(dir, file)));
  }
  return { v: hash.digest("hex").slice(0, 8), year: new Date().getUTCFullYear() };
}
