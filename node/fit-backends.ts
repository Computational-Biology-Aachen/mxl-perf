/**
 * mxlweb-core's parameter Jacobian: finite differences ("lm", fit_wrapper.c's lmdif) vs
 * codegen forward sensitivities ("lm-jacobian", jacobian_wrapper.c's lmder over
 * `buildJacobianWat`). One backend per process, so memory is per backend.
 *
 * Usage: tsx --conditions=svelte fit-backends.ts CONFIG.json BACKEND
 * CONFIG: {dir, theta, dataT, dataY (target-major), y0, p0, rtol, atol, maxfev, repeats}
 * Prints one JSON row.
 */
import { mathImports } from "@computational-biology-aachen/mxlweb-core/backends/wasm";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

type Builder = {
  buildWat(): string;
  buildJacobianWat(theta: string[]): string;
  lower(): { varNames: string[]; parNames: string[] };
  resolveParameters(): number[];
};

type Module = {
  addFunction(fn: (...args: unknown[]) => unknown, sig: string): number;
  _malloc(n: number): number;
  _free(p: number): void;
  _set_model_fn(i: number): void;
  _fit_init(...a: number[]): number;
  _fit_chunk(maxfev: number): number;
  _fit_get_nfev(): number;
  _fit_get_residual_norm(): number;
  _fit_get_params(p: number): void;
  _fit_free(): void;
  _jacobian_set_plain_fn(i: number): void;
  _jacobian_set_augmented_fn(i: number): void;
  _jacobian_init(...a: number[]): number;
  _jacobian_chunk(maxfev: number): number;
  _jacobian_get_nfev(): number;
  _jacobian_get_residual_norm(): number;
  _jacobian_get_params(p: number): void;
  _jacobian_free(): void;
  HEAPF64: Float64Array;
  HEAP32: Int32Array;
  wasmMemory: WebAssembly.Memory;
};

const cfg = JSON.parse(readFileSync(process.argv[2], "utf8"));
const backend: "lm" | "lm-jacobian" = process.argv[3] as "lm" | "lm-jacobian";
const staticDir = resolve(import.meta.dirname, "../../../pkg-js/mxlweb-core/static/wasm");
const require = createRequire(import.meta.url);

function loadCjs(file: string, extra = ""): unknown {
  const m = { exports: {} as Record<string, unknown> };
  new Function("module", "exports", "require", "__dirname", "__filename",
    readFileSync(resolve(staticDir, file), "utf8") + extra,
  )(m, m.exports, require, staticDir, resolve(staticDir, file));
  return m.exports;
}
const RadauModule = loadCjs("radau5.js") as (o: object) => Promise<Module>;
const wat2wasm = (loadCjs("wat-compiler.js") as { default: (s: string) => Uint8Array }).default;

const rssStart = process.memoryUsage().rss;
const em = await RadauModule({ wasmBinary: readFileSync(resolve(staticDir, "radau5.wasm")) });
const builder = ((await import(pathToFileURL(resolve(cfg.dir, "model.ts")).href)) as {
  initModel(): Builder;
}).initModel();
const ir = builder.lower();
const thetaIdx: number[] = cfg.theta.map((n: string) => {
  const i = ir.parNames.indexOf(n);
  if (i < 0) throw new Error(`no parameter ${n}`);
  return i;
});

function compile(wat: string): number {
  const inst = new WebAssembly.Instance(new WebAssembly.Module(wat2wasm(wat)), {
    env: { memory: em.wasmMemory },
    math: mathImports() as WebAssembly.ModuleImports,
  });
  return em.addFunction(inst.exports.fcn as (...a: unknown[]) => void, "vidiii");
}
const tCg0 = performance.now();
const rhsWat = builder.buildWat();
const jacWat = backend === "lm-jacobian" ? builder.buildJacobianWat(cfg.theta) : "";
const tCg1 = performance.now();
const rhsIdx = compile(rhsWat);
const augIdx = backend === "lm-jacobian" ? compile(jacWat) : -1;
const tCg2 = performance.now();

const f64 = (v: number[]) => { const p = em._malloc(Math.max(v.length, 1) * 8); em.HEAPF64.set(v, p / 8); return p; };
const i32 = (v: number[]) => { const p = em._malloc(Math.max(v.length, 1) * 4); em.HEAP32.set(v, p / 4); return p; };

const nY: number = cfg.y0.length;
const nT: number = cfg.dataT.length;
const scale = Array.from({ length: nY }, (_, k) =>
  Math.max(...cfg.dataY.slice(k * nT, (k + 1) * nT).map(Math.abs), 1e-12));
const api = backend === "lm"
  ? { init: em._fit_init, chunk: em._fit_chunk, nfev: em._fit_get_nfev, norm: em._fit_get_residual_norm, params: em._fit_get_params, free: em._fit_free }
  : { init: em._jacobian_init, chunk: em._jacobian_chunk, nfev: em._jacobian_get_nfev, norm: em._jacobian_get_residual_norm, params: em._jacobian_get_params, free: em._jacobian_free };

function init(): number {
  if (backend === "lm") em._set_model_fn(rhsIdx);
  else { em._jacobian_set_plain_fn(rhsIdx); em._jacobian_set_augmented_fn(augIdx); }
  const ptrs = [
    f64(cfg.y0), f64(cfg.p0), i32(thetaIdx), i32(thetaIdx.map(() => 0)),
    i32(Array(nY).fill(0)), i32([...Array(nY).keys()]), f64(scale),
    i32([0]), i32([0]), i32([1]), i32([nT]), f64([cfg.dataT[nT - 1]]), f64([0]),
    f64(cfg.dataT), f64(cfg.dataY),
  ];
  const [y0, pars, fit, logf, kind, index, sc, ovr, expKind, expNSeg, expNPts, segT, segOvr, dataT, dataY] = ptrs;
  const rc = api.init.call(em,
    nY, y0, cfg.p0.length, pars, thetaIdx.length, fit, logf,
    nY, kind, index, sc,
    0, ovr, 1, expKind, expNSeg, expNPts, 1, segT, segOvr, nT, dataT, dataY,
    0, 0, cfg.rtol, cfg.atol, 1e-8, 1e6, -1, 0);
  ptrs.forEach((p) => em._free(p));
  if (rc !== 0) throw new Error(`init failed: ${rc}`);
  return rc;
}

const now = () => performance.now() / 1e3;
const row: Record<string, unknown> = {
  backend, n_y: nY, n_theta: thetaIdx.length,
  codegen_s: (tCg1 - tCg0) / 1e3, compile_s: (tCg2 - tCg1) / 1e3,
};

// One residual (init) and the first iteration (one Jacobian + a trial step), median.
const inits: number[] = [];
const firsts: number[] = [];
for (let r = 0; r < cfg.repeats; r++) {
  let t0 = now(); init(); inits.push(now() - t0);
  // lmdif counts its finite-difference evaluations as nfev, lmder doesn't count Jacobians.
  t0 = now(); api.chunk.call(em, backend === "lm" ? thetaIdx.length + 1 : 1); firsts.push(now() - t0);
  api.free.call(em);
}
const med = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
row.init_s = med(inits);
row.first_iter_s = med(firsts);

// Full fit.
const fits: number[] = [];
let info = 0;
for (let r = 0; r < cfg.repeats; r++) {
  init();
  const t0 = now();
  do { info = api.chunk.call(em, cfg.maxfev); } while (info === 5 && now() - t0 < cfg.fitBudget);
  fits.push(now() - t0);
  if (r < cfg.repeats - 1) api.free.call(em);
}
row.fit_s = med(fits);
row.info = info;
row.nfev = api.nfev.call(em);
row.residual_norm = api.norm.call(em);
const out = em._malloc(cfg.p0.length * 8);
api.params.call(em, out);
row.params = Array.from(em.HEAPF64.subarray(out / 8, out / 8 + thetaIdx.length));
api.free.call(em);
row.wasm_memory_bytes = em.wasmMemory.buffer.byteLength;
row.rss_bytes = process.resourceUsage().maxRSS * 1024;
row.rss_start_bytes = rssStart;
console.log(JSON.stringify(row));
