/**
 * System B: Zero-Vector Client-Side BM25 Retrieval Engine
 * 
 * Runs in-browser or Node.js with zero dependencies.
 * Includes tokenization, stopword filtering, and Porter stemmer approximation.
 */

const STOPWORDS = new Set([
  "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
  "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
  "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further",
  "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
  "how", "i", "if", "in", "into", "is", "it", "its", "itself", "me", "more", "most", "my", "myself",
  "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
  "out", "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
  "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to",
  "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while",
  "who", "whom", "why", "with", "would", "you", "your", "yours", "yourself", "yourselves"
]);

function stem(word) {
  if (word.length <= 3) return word;
  if (word.endsWith("sses")) return word.slice(0, -2);
  if (word.endsWith("ies")) return word.slice(0, -2);
  if (word.endsWith("s") && !word.endsWith("ss")) return word.slice(0, -1);
  if (word.endsWith("eed") && word.length > 4) return word.slice(0, -1);
  if (word.endsWith("ed") && word.length > 4) return word.slice(0, -2);
  if (word.endsWith("ing") && word.length > 5) return word.slice(0, -3);
  if (word.endsWith("tional")) return word.slice(0, -4) + "e";
  if (word.endsWith("ation")) return word.slice(0, -3) + "e";
  if (word.endsWith("able") && word.length > 6) return word.slice(0, -4);
  return word;
}

function tokenize(text, useStemming = true) {
  const matches = text.toLowerCase().match(/\b[a-z0-9]+\b/g) || [];
  const tokens = [];
  for (const m of matches) {
    if (!STOPWORDS.has(m)) {
      tokens.push(useStemming ? stem(m) : m);
    }
  }
  return tokens;
}

class BM25Retriever {
  constructor(k1 = 1.2, b = 0.75, useStemming = true) {
    this.k1 = k1;
    this.b = b;
    this.useStemming = useStemming;
    this.chunkIds = [];
    this.docLengths = [];
    this.avgdl = 0;
    this.termFreqs = [];
    this.docFreqs = {};
    this.idf = {};
    this.N = 0;
  }

  fit(chunks) {
    this.chunkIds = [];
    this.docLengths = [];
    this.termFreqs = [];
    this.docFreqs = {};
    this.N = chunks.length;

    let totalLength = 0;
    for (const chunk of chunks) {
      this.chunkIds.push(chunk.id);
      const tokens = tokenize(chunk.text, this.useStemming);
      const len = tokens.length;
      this.docLengths.push(len);
      totalLength += len;

      const tf = {};
      for (const t of tokens) {
        tf[t] = (tf[t] || 0) + 1;
      }
      this.termFreqs.push(tf);

      for (const t of Object.keys(tf)) {
        this.docFreqs[t] = (this.docFreqs[t] || 0) + 1;
      }
    }

    this.avgdl = this.N > 0 ? totalLength / this.N : 0;

    // Robertson-Spärck Jones IDF
    this.idf = {};
    for (const [term, df] of Object.entries(this.docFreqs)) {
      this.idf[term] = Math.log(((this.N - df + 0.5) / (df + 0.5)) + 1.0);
    }
  }

  search(query, topK = 3) {
    const queryTokens = tokenize(query, this.useStemming);
    const scores = new Float32Array(this.N);

    for (const token of queryTokens) {
      const idfVal = this.idf[token];
      if (idfVal === undefined) continue;

      for (let i = 0; i < this.N; i++) {
        const tf = this.termFreqs[i][token] || 0;
        if (tf === 0) continue;
        const docLen = this.docLengths[i];
        const num = tf * (this.k1 + 1.0);
        const den = tf + this.k1 * (1.0 - this.b + this.b * (docLen / this.avgdl));
        scores[i] += idfVal * (num / den);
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
  module.exports = { BM25Retriever, tokenize, stem };
}
if (typeof window !== "undefined") {
  window.BM25Retriever = BM25Retriever;
  window.tokenize = tokenize;
}
