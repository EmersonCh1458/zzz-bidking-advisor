// Headless render harness for src/zzz_auction/static/hud.html.
//
// Usage: node hud_render_harness.js <hud.html> <payloads.json>
//
// Evaluates the HUD's own <script> against a stub DOM, calls render() once per
// payload and prints the resulting element state as JSON.  The Python test
// (tests/test_playtest_fixes.py::HudInstructionTests) asserts on that JSON, so
// the instruction row is guarded by what the HUD actually renders rather than
// by a grep over the markup.
const fs = require("fs");
const vm = require("vm");

const [, , hudPath, payloadPath] = process.argv;
if (!hudPath || !payloadPath) {
  console.error("usage: node hud_render_harness.js <hud.html> <payloads.json>");
  process.exit(2);
}

const html = fs.readFileSync(hudPath, "utf8");
const match = html.match(/<script>([\s\S]*?)<\/script>/);
if (!match) {
  console.error("no <script> block found in " + hudPath);
  process.exit(2);
}

function makeEl(id) {
  return {
    id,
    className: "",
    textContent: "",
    innerHTML: "",
    title: "",
    hidden: false,
    classList: { toggle() {} },
    getBoundingClientRect: () => ({ height: 94 }),
    addEventListener() {},
    setPointerCapture() {},
    releasePointerCapture() {},
  };
}

const els = new Map();
const sandbox = {
  document: {
    getElementById(id) {
      if (!els.has(id)) els.set(id, makeEl(id));
      return els.get(id);
    },
  },
  window: { addEventListener() {}, devicePixelRatio: 1 },
  // poll() must never resolve: the harness drives render() itself.
  fetch: () => new Promise(() => {}),
  setTimeout: () => 0,
  console,
};
vm.createContext(sandbox);
vm.runInContext(match[1], sandbox);

function snapshot() {
  const out = {};
  for (const [id, el] of els) {
    out[id] = {
      className: el.className,
      textContent: el.textContent,
      innerHTML: el.innerHTML,
      title: el.title,
      hidden: el.hidden,
    };
  }
  return out;
}

const payloads = JSON.parse(fs.readFileSync(payloadPath, "utf8"));
const results = payloads.map((payload) => {
  sandbox.render(payload);
  return snapshot();
});
process.stdout.write(JSON.stringify(results));
