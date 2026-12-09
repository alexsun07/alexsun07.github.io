// Cache-busting token for the stylesheet and scripts: changes on every build.
export default function () {
  return { v: Date.now().toString(36) };
}
