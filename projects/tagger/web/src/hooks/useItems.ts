import { useEffect, useState } from "react"

import { api, type Item } from "@/lib/api"

/** The items for `ids` (in that order), refetched when `version` changes (a tag or a score was edited). Shows the
 * previous items until the new ones arrive. */
export function useItems(
  name: string,
  ids: number[],
  version: unknown,
  limit = 120
) {
  const [items, setItems] = useState<Item[]>([])
  const key = ids.slice(0, limit).join(",")

  useEffect(() => {
    if (!name || !key) return
    let live = true
    api
      .items(name, key.split(",").map(Number))
      .then((r) => live && setItems(r))
      .catch(() => live && setItems([]))
    return () => {
      live = false
    }
  }, [name, key, version])

  return { items: key ? items : [], total: ids.length }
}
