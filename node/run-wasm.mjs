// W2: the website pipeline in Node. Argument: a JSON config file; prints a JSON result.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const cfg = JSON.parse(readFileSync(process.argv[2], "utf8"));
const staticDir = resolve(import.meta.dirname, "../../../pkg-js/mxlweb-core/static/wasm");
const require = createRequire(import.meta.url);
// radau5.js is CommonJS inside a "type": "module" package, so require() rejects it.
const radauMod = { exports: {} };
new Function("module", "exports", "require", "__dirname", "__filename",
  readFileSync(resolve(staticDir, "radau5.js"), "utf8"),
)(radauMod, radauMod.exports, require, staticDir, resolve(staticDir, "radau5.js"));
const RadauModule = radauMod.exports;

function loadWatCompiler() {
  const js = readFileSync(resolve(staticDir, "wat-compiler.js"), "utf8");
  const mod = { exports: {} };
  new Function("module", "exports", js)(mod, mod.exports);
  return mod.exports.default;
}

const mathImports = {
  exp: Math.exp, log: Math.log, sin: Math.sin, cos: Math.cos, tan: Math.tan,
  asin: Math.asin, acos: Math.acos, atan: Math.atan, sinh: Math.sinh, cosh: Math.cosh,
  tanh: Math.tanh, asinh: Math.asinh, acosh: Math.acosh, atanh: Math.atanh,
  factorial: (x) => { let r = 1; for (let i = 2; i <= x; i++) r *= i; return r; },
  pow: Math.pow, max: Math.max, min: Math.min, rem: (a, b) => a % b,
};

const t0 = performance.now();
const em = await RadauModule({ wasmBinary: readFileSync(resolve(staticDir, "radau5.wasm")) });
const t1 = performance.now();
const bytes = loadWatCompiler()(cfg.wat);
const t2 = performance.now();
const compiled = await WebAssembly.compile(bytes.buffer);
const needed = WebAssembly.Module.imports(compiled).filter((i) => i.module === "math");
const math = Object.fromEntries(needed.map((i) => [i.name, mathImports[i.name] ?? (() => { throw new Error(`no math import ${i.name}`); })]));
const instance = await WebAssembly.instantiate(compiled, { env: { memory: em.wasmMemory }, math });
const idx = em.addFunction(instance.exports.fcn, "vidiii");
const t3 = performance.now();

const n = cfg.y0.length;
const yPtr = em._malloc(n * 8);
const parPtr = em._malloc(Math.max(cfg.pars.length, 1) * 8);
const dPtr = em._malloc(n * 8);
em.HEAPF64.set(cfg.pars, parPtr / 8);

function once() {
  em.HEAPF64.set(cfg.y0, yPtr / 8);
  em._set_model_fn(idx);
  em._init_output(1000, n);
  const idid = em[`_run_${cfg.solver}`](n, 0, cfg.t_end, yPtr, parPtr, cfg.rtol, cfg.atol, 0, cfg.nmax);
  const steps = em._get_out_n();
  const tPtr = em._get_out_t() / 8;
  const yOut = em._get_out_y() / 8;
  // Same copy-out the worker does, so W2 reflects what a site pays.
  const time = Array.from(em.HEAPF64.subarray(tPtr, tPtr + steps));
  const values = Array.from({ length: steps }, (_, s) =>
    Array.from(em.HEAPF64.subarray(yOut + s * n, yOut + (s + 1) * n)));
  em._free_output();
  return { idid, steps, time, values };
}

let first = once(); // warm-up
const probe0 = performance.now();
first = once();
const single = (performance.now() - probe0) / 1000;
const batch = Math.max(1, Math.ceil(0.005 / Math.max(single, 1e-7)));
const samples = [];
const started = performance.now();
for (let i = 0; i < cfg.samples; i++) {
  if (i >= 3 && performance.now() - started > cfg.budget_s * 1000) break;
  const s0 = performance.now();
  for (let b = 0; b < batch; b++) once();
  samples.push((performance.now() - s0) / 1000 / batch);
}

em.HEAPF64.set(cfg.y0, yPtr / 8);
const callCount = 20000;
const s0 = performance.now();
for (let i = 0; i < callCount; i++) instance.exports.fcn(n, 0, yPtr, dPtr, parPtr);
const rhsNs = ((performance.now() - s0) / callCount) * 1e6;

const yEnd = Array.from(em.HEAPF64.subarray(yPtr / 8, yPtr / 8 + n));
const final = once();
console.log(JSON.stringify({
  setup: { instantiate_runtime_s: (t1 - t0) / 1e3, wat2wasm_s: (t2 - t1) / 1e3, compile_s: (t3 - t2) / 1e3 },
  samples_s: samples,
  batch,
  idid: final.idid,
  n_steps: final.steps,
  y_end: Array.from(em.HEAPF64.subarray(yPtr / 8, yPtr / 8 + n)),
  rhs_js_call_ns: rhsNs,
  _y_probe: yEnd.length,
  // ru_maxrss survives exec, so it would report the parent Python process.
  peak_rss_kb: Number(readFileSync("/proc/self/status", "utf8").match(/VmHWM:\s+(\d+)/)[1]),
}));
