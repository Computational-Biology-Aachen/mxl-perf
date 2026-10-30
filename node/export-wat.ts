/** Write `<dir>/model.json` ({wat, varNames, parNames, pars}) from `<dir>/model.ts`. */
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

type Builder = {
  buildWat(): string;
  lower(): { varNames: string[]; parNames: string[] };
  resolveParameters(): number[];
};

const dir = process.argv[2];
const mod = (await import(pathToFileURL(resolve(dir, "model.ts")).href)) as {
  initModel(): Builder;
};
const builder = mod.initModel();
const ir = builder.lower();
writeFileSync(
  resolve(dir, "model.json"),
  JSON.stringify({
    wat: builder.buildWat(),
    varNames: ir.varNames,
    parNames: ir.parNames,
    pars: builder.resolveParameters(),
  }),
);
