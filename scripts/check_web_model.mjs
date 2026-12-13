/* Compare docs/inference.js against logits computed by NumPy.
 *
 * The page re-implements the forward pass in JavaScript, so the only thing
 * that makes its numbers trustworthy is this check: scripts/export_web_model.py
 * writes the logits of a spread of MNIST images with NumPy, node recomputes
 * them from docs/model.json, and any disagreement beyond float32 rounding is a
 * failure.
 *
 * Usage: node scripts/check_web_model.mjs docs/model.json <cases.json>
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const TOLERANCE = 1e-3;

const [modelPath, casesPath] = process.argv.slice(2);
if (!modelPath || !casesPath) {
  console.error("usage: node scripts/check_web_model.mjs docs/model.json cases.json");
  process.exit(2);
}

const here = dirname(fileURLToPath(import.meta.url));
vm.runInThisContext(readFileSync(resolve(here, "..", "docs", "inference.js"), "utf8"));
const { createModel, forward } = globalThis.MLPWeb;

const model = createModel(JSON.parse(readFileSync(modelPath, "utf8")));
const { cases } = JSON.parse(readFileSync(casesPath, "utf8"));

let worst = 0;
let worstIndex = null;
let argmaxMismatches = 0;

for (const testCase of cases) {
  const { logits, prediction } = forward(model, testCase.x);
  for (let i = 0; i < logits.length; i += 1) {
    const difference = Math.abs(logits[i] - testCase.logits[i]);
    if (difference > worst) {
      worst = difference;
      worstIndex = testCase.index;
    }
  }
  let expected = 0;
  for (let i = 1; i < testCase.logits.length; i += 1) {
    if (testCase.logits[i] > testCase.logits[expected]) expected = i;
  }
  if (expected !== prediction) argmaxMismatches += 1;
}

const passed = worst <= TOLERANCE && argmaxMismatches === 0;
console.log(
  `checked ${cases.length} images | max |delta logit| = ${worst.toExponential(2)}` +
    ` (image ${worstIndex}) | argmax mismatches: ${argmaxMismatches}` +
    ` | tolerance ${TOLERANCE}`,
);
process.exit(passed ? 0 : 1);
