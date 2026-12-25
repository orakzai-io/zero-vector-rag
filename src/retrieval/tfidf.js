/**
 * Ablation: Client-Side Raw TF-IDF Retrieval Engine
 * 
 * Demonstrates retrieval accuracy when length normalization (b)
 * and term saturation (k1) are omitted.
 */

const _tfidfTokenize = (typeof require === "function")
  ? require("./bm25.js").tokenize
  : (typeof window !== "undefined" ? window.tokenize : tokenize);

class TFIDFRetriever {
  constructor(useStemming = true) {
    this.useStemming = useStemming;
    this.chunkIds = [];
    this.termFreqs = [];
    this.docFreqs = {};
    this.idf = {};
    this.N = 0;
  }

  fit(chunks) {
    this.chunkIds = [];
    this.termFreqs = [];
    this.docFreqs = {};
    this.N = chunks.length;

    for (const chunk of chunks) {
      this.chunkIds.push(chunk.id);
      const tokens = _tfidfTokenize(chunk.text, this.useStemming);
      const tf = {};
      for (const t of tokens) {
        tf[t] = (tf[t] || 0) + 1;
      }
      this.termFreqs.push(tf);

      for (const t of Object.keys(tf)) {
        this.docFreqs[t] = (this.docFreqs[t] || 0) + 1;
      }
    }

    this.idf = {};
    for (const [term, df] of Object.entries(this.docFreqs)) {
      this.idf[term] = Math.log((this.N / (df + 1.0)) + 1.0);
    }
  }

  search(query, topK = 3) {
    const queryTokens = _tfidfTokenize(query, this.useStemming);
    const scores = new Float32Array(this.N);

    for (const token of queryTokens) {
      const idfVal = this.idf[token];
      if (idfVal === undefined) continue;

      for (let i = 0; i < this.N; i++) {
        const tf = this.termFreqs[i][token] || 0;
        if (tf > 0) {
          scores[i] += tf * idfVal;
        }
      }
    }

    const results = [];
    for (let i = 0; i < this.N; i++) {
      results.push({ id: this.chunkIds[i], score: scores[i] });
    }
    results.sort((a, b) => b.score - a.score);
    return results.slice(0, topK);
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { TFIDFRetriever };
}
if (typeof window !== "undefined") {
  window.TFIDFRetriever = TFIDFRetriever;
}
