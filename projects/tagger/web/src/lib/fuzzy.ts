// Typo-tolerant matching of what is typed against a list of names (the tag box's suggestions).

const SEPARATORS = /[:\-_/\s]+/

/** Edit distance between `a` and `b` counting a swap of two neighbours as one edit ("spceis" is one edit from
 * "species"); gives up and returns `limit + 1` once it is certain to exceed `limit`. */
export function editDistance(a: string, b: string, limit = Infinity): number {
  if (Math.abs(a.length - b.length) > limit) return limit + 1
  let prev2: number[] = []
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j)
  for (let i = 1; i <= a.length; i++) {
    const row = [i]
    let best = i
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1
      let d = Math.min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1])
        d = Math.min(d, prev2[j - 2] + 1)
      row.push(d)
      best = Math.min(best, d)
    }
    if (best > limit) return limit + 1
    prev2 = prev
    prev = row
  }
  return prev[b.length]
}

/** How many typos a query of this length is forgiven: none for a short one, which would match too much. */
export function allowedTypos(length: number): number {
  return length <= 3 ? 0 : length <= 6 ? 1 : 2
}

function isSubsequence(q: string, t: string): boolean {
  let i = 0
  for (const c of t) if (c === q[i]) i++
  return i === q.length
}

/** A score for `name` against `query` (lower is better), or null if it does not match: the query inside the name (at
 * its start, at a word of it, anywhere), then its letters in order ("spln" for "species:lion"), then a name, a word of
 * it or the start of it that is a few typos away from the query. */
export function fuzzyScore(query: string, name: string): number | null {
  const q = query.trim().toLowerCase()
  const t = name.toLowerCase()
  if (!q) return 0
  const at = t.indexOf(q)
  if (at === 0) return 0
  if (at > 0) return SEPARATORS.test(t[at - 1]) ? 1 : 2
  if (isSubsequence(q, t)) return 10
  const limit = allowedTypos(q.length)
  if (limit === 0) return null
  // Typos: compare with the name, its words, and the name from each word on ("snow-leopard" inside
  // "species:snow-leopard"), separators alike, and with the start of the name as long as what was typed.
  const qn = q.split(SEPARATORS).join(" ")
  const words = t.split(SEPARATORS).filter(Boolean)
  const candidates = [words.join(" ")]
  for (let i = 0; i < words.length; i++)
    candidates.push(words.slice(i).join(" "))
  for (const w of words) candidates.push(w)
  const whole = words.join(" ")
  for (let n = qn.length - 1; n <= qn.length + 1; n++)
    if (n > 0 && n < whole.length) candidates.push(whole.slice(0, n))
  let best = limit + 1
  for (const c of candidates)
    if (c[0] === qn[0]) best = Math.min(best, editDistance(qn, c, limit)) // a typo seldom hits the first letter
  return best <= limit ? 20 + best * 3 : null
}

/** The names that match `query`, best first (names tied on score keep their order: the caller's, e.g. most used first).
 * An empty query keeps them all. */
export function fuzzyFilter(query: string, names: readonly string[]): string[] {
  if (!query.trim()) return [...names]
  const scored: { name: string; score: number; at: number }[] = []
  names.forEach((name, at) => {
    const score = fuzzyScore(query, name)
    if (score !== null) scored.push({ name, score, at })
  })
  return scored
    .sort((a, b) => a.score - b.score || a.at - b.at)
    .map((s) => s.name)
}
