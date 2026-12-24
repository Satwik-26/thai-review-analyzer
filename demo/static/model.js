// Re-implements sklearn's TfidfVectorizer(analyzer="char_wb", ngram_range=(2,4), sublinear_tf=True)
// + LogisticRegression.predict_proba, so the browser gives the same numbers as Python.
function charWbNgrams(text) {
  const out = [];
  for (const word of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const w = Array.from(" " + word + " ");  // code points, like Python str indexing
    for (let n = 2; n <= 4; n++) {
      let offset = 0;
      out.push(w.slice(0, n).join(""));
      while (offset + n < w.length) { offset++; out.push(w.slice(offset, offset + n).join("")); }
      if (offset === 0) break;  // short word counted once, as sklearn does
    }
  }
  return out;
}

function makeModel(m) {
  const index = new Map(m.ngrams.map((g, i) => [g, i]));
  return {
    predictProba(text) {
      const tf = new Map();
      for (const g of charWbNgrams(text)) {
        const i = index.get(g);
        if (i !== undefined) tf.set(i, (tf.get(i) || 0) + 1);
      }
      let norm = 0;
      const x = [];
      for (const [i, c] of tf) { const v = (1 + Math.log(c)) * m.idf[i]; x.push([i, v]); norm += v * v; }
      norm = Math.sqrt(norm) || 1;
      const z = m.intercept.map((b, k) => x.reduce((s, [i, v]) => s + m.coef[k][i] * v / norm, b));
      const mx = Math.max(...z), e = z.map(v => Math.exp(v - mx)), sum = e.reduce((a, b) => a + b, 0);
      return e.map(v => v / sum);
    },
    tags(text) {
      // Same rule as src/complaints.py: substring match, skipped right after a negation such as ไม่ ("not")
      const hit = w => { for (let i = text.indexOf(w); i !== -1; i = text.indexOf(w, i + 1)) if (!m.negations.some(n => text.slice(0, i).endsWith(n))) return true; return false; };
      return Object.keys(m.aspects).filter(a => m.aspects[a].some(hit)).sort();
    },
  };
}

if (typeof module !== "undefined") module.exports = { charWbNgrams, makeModel };
