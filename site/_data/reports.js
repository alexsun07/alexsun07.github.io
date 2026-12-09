import path from "node:path";
import { loadReports } from "../../lib/reports.js";

export default function () {
  return loadReports(path.resolve("reports"));
}
