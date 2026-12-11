import path from "node:path";
import { loadPosts } from "../../lib/posts.js";
import { DIVE } from "../../lib/config.js";

export default function () {
  return loadPosts(path.resolve("posts"), { base: DIVE, sectionTitle: "AI Deep Dive" });
}
