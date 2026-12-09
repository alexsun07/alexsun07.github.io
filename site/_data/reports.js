import path from "node:path";
import { loadReports } from "../../lib/reports.js";
import { BASE } from "../../lib/config.js";

export default function () {
  return loadReports(path.resolve("reports"), { base: BASE });
}
