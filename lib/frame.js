// The header and footer that the site puts around standalone post pages live in
// shadow roots, so they need the site's stylesheet in a form that works there:
//
//   frame.css         the compiled stylesheet with `:root` and `html` pointed at
//                     the wrapper element (.fr) that stands in for the document
//                     root inside the shadow root
//   frame-global.css  the parts that only work at document level: @font-face and
//                     @property rules, which register names and fonts and style
//                     nothing, followed by the few rules below that place the
//                     frame in the page.

// Document-level rules of a post page. They only touch the frame's own elements
// (<ai-frame>, the scrim) and, to make room for the sidebar, the left padding of
// <body>; nothing here styles the content of the page.
const PAGE = `
:root{--fr-side:17rem;--fr-ease:cubic-bezier(.2,.7,.2,1)}
ai-frame{display:block}
ai-frame[data-part=header]{position:sticky;top:0;z-index:40;min-height:3.5rem;transition:margin-left .32s var(--fr-ease)}
ai-frame[data-part=side]{position:fixed;z-index:39;top:3.5rem;bottom:0;left:0;width:var(--fr-side);max-width:86vw;transform:translateX(-102%);transition:transform .32s var(--fr-ease)}
.fr-scrim{position:fixed;inset:3.5rem 0 0;z-index:38;background:rgb(0 0 0/.38);opacity:0;pointer-events:none;transition:opacity .25s}
html.fr-side-on ai-frame[data-part=side]{transform:none}
@media (min-width:64rem){
body{transition:padding-left .32s var(--fr-ease)}
html.fr-side-on body{padding-left:var(--fr-side)}
html.fr-side-on ai-frame[data-part=header]{margin-left:calc(var(--fr-side)*-1)}
}
@media (min-width:80rem){
html:not(.fr-side-off) ai-frame[data-part=side]{transform:none}
html:not(.fr-side-off) body{padding-left:var(--fr-side)}
html:not(.fr-side-off) ai-frame[data-part=header]{margin-left:calc(var(--fr-side)*-1)}
}
@media (max-width:63.99rem){html.fr-side-on .fr-scrim{opacity:1;pointer-events:auto}}
@media (prefers-reduced-motion:no-preference){
@view-transition{navigation:auto}
::view-transition-group(*){animation-duration:.3s;animation-timing-function:cubic-bezier(.2,.7,.2,1)}
::view-transition-old(root),::view-transition-new(root){animation-duration:.24s}
ai-frame[data-part=header]{view-transition-name:site-header}
ai-frame[data-part=side]{view-transition-name:dive-side}
html.fr-in body{animation:fr-in .4s ease-out backwards}
@keyframes fr-in{from{opacity:0}}
}
@media (prefers-reduced-motion:reduce){ai-frame,body,.fr-scrim{transition:none!important}}
`.replace(/\n/g, "");

export function makeFrameCss(css) {
  const global = [];
  let frame = css.replace(/@font-face\{[^}]*\}/g, (m) => (global.push(m), ""));
  for (const m of css.match(/@property [^{]+\{[^}]*\}/g) || []) global.push(m);
  frame = frame.replaceAll(":root", ".fr").replace(/(^|[{},])html(?=[.:[\s,{>~+])/g, "$1.fr");
  // The wrapper is not rendered until this file has loaded (it carries an inline
  // display:none), so the frame never shows unstyled and nothing in it starts a
  // transition from the browser's default look.
  frame += ".fr{display:block!important}";
  return { frame, global: global.join("") + PAGE };
}
