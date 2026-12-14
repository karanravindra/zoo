import { useSyncExternalStore } from "react"

const root = document.documentElement

function subscribe(onChange: () => void) {
  // The theme provider toggles a `dark` class on <html>, whether the choice is explicit or follows the system.
  const observer = new MutationObserver(onChange)
  observer.observe(root, { attributes: true, attributeFilter: ["class"] })
  return () => observer.disconnect()
}

/** Whether the page is in dark mode right now. */
export function useIsDark(): boolean {
  return useSyncExternalStore(subscribe, () => root.classList.contains("dark"))
}
