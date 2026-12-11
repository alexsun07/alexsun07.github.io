// The header and footer that the site puts around standalone post pages live in
// shadow roots, so they need the site's stylesheet in a form that works there:
//
//   frame.css         the compiled stylesheet with `:root` and `html` pointed at
//                     the wrapper element (.fr) that stands in for the document
//                     root inside the shadow root
//   frame-global.css  the parts that only work at document level: @font-face and
//                     @property rules. They register names and fonts and style
//                     nothing, so they are safe to load into any page.

export function makeFrameCss(css) {
  const global = [];
  let frame = css.replace(/@font-face\{[^}]*\}/g, (m) => (global.push(m), ""));
  for (const m of css.match(/@property [^{]+\{[^}]*\}/g) || []) global.push(m);
  frame = frame.replaceAll(":root", ".fr").replace(/(^|[{},])html(?=[.:[\s,{>~+])/g, "$1.fr");
  // The wrapper is hidden until this file has loaded, so the frame never shows unstyled.
  frame += ".fr{visibility:visible!important}";
  return { frame, global: global.join("") };
}
