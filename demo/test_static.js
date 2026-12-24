// Checks the browser model against sklearn's predictions: node demo/test_static.js
const { makeModel } = require("./static/model.js");
const m = makeModel(require("./static/model.json"));
const ref = require("./static_ref.json");
let maxDiff = 0, argmaxMismatch = 0;
ref.texts.forEach((t, j) => {
  const p = m.predictProba(t);
  p.forEach((v, k) => { maxDiff = Math.max(maxDiff, Math.abs(v - ref.probs[j][k])); });
  if (p.indexOf(Math.max(...p)) !== ref.probs[j].indexOf(Math.max(...ref.probs[j]))) argmaxMismatch++;
});
console.log(`max prob diff ${maxDiff.toFixed(4)}, argmax mismatches ${argmaxMismatch}/${ref.texts.length}`);
if (JSON.stringify(m.tags("อาหารไม่อร่อย รอนานมาก")) !== '["food","wait"]' || m.tags("ราคาไม่แพง ไม่ต้องรอนาน ไม่เหม็นคาว").length) throw new Error("tags mismatch");
if (maxDiff > 0.01 || argmaxMismatch > 3) process.exit(1);
