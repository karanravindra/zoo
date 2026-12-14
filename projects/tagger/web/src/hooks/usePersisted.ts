import { useCallback, useState } from "react"

const PREFIX = "tagger."

function read<T>(
  key: string,
  initial: T,
  valid?: (value: unknown) => boolean
): T {
  try {
    const raw = localStorage.getItem(PREFIX + key)
    if (raw === null) return initial
    const value: unknown = JSON.parse(raw)
    // Without a check, a saved value must at least be the kind of thing the default is.
    const ok = valid ? valid(value) : typeof value === typeof initial
    return ok ? (value as T) : initial
  } catch {
    return initial // storage blocked, or something else wrote a non-JSON value
  }
}

function write(key: string, value: unknown) {
  try {
    localStorage.setItem(PREFIX + key, JSON.stringify(value))
  } catch {
    // Private mode or a full quota: the choice just lasts until the page closes.
  }
}

/** `useState` that survives a reload: the value is read from localStorage (`tagger.<key>`) and written on every change.
 * A saved value that fails `valid` (a model that is gone, an old format) is ignored. When `key` changes, which is how a
 * choice is kept per dataset (`model:${name}`), the value of the new key is shown. Pass a module-level `valid` and
 * `initial`, so `set` stays the same function between renders. */
export function usePersisted<T>(
  key: string,
  initial: T,
  valid?: (value: unknown) => boolean
): [T, (next: T | ((current: T) => T)) => void] {
  const [state, setState] = useState(() => ({
    key,
    value: read(key, initial, valid),
  }))
  const value = state.key === key ? state.value : read(key, initial, valid)
  const set = useCallback(
    (next: T | ((current: T) => T)) => {
      setState((prev) => {
        const current =
          prev.key === key ? prev.value : read(key, initial, valid)
        const value =
          typeof next === "function" ? (next as (c: T) => T)(current) : next
        write(key, value) // the same value if React runs an updater twice
        return { key, value }
      })
    },
    [key, initial, valid]
  )
  return [value, set]
}

export const oneOf =
  (...allowed: unknown[]) =>
  (value: unknown) =>
    allowed.includes(value)
