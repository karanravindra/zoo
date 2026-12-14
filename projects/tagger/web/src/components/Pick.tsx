import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"

export interface Option {
  value: string
  label: string
  group?: string
}

/** A dropdown over a list of options, optionally grouped. `value` is "" when nothing is picked. */
export function Pick({
  value,
  onChange,
  options,
  placeholder = "Choose",
  className,
  size,
  disabled,
}: {
  value: string
  onChange: (value: string) => void
  options: Option[]
  placeholder?: string
  className?: string
  size?: "sm" | "default"
  disabled?: boolean
}) {
  const groups = [...new Set(options.map((o) => o.group ?? ""))]
  return (
    <Select
      value={value || null}
      onValueChange={(v) => onChange(v ?? "")}
      items={options.map(({ value, label }) => ({ value, label }))}
      disabled={disabled}
    >
      <SelectTrigger className={className} size={size}>
        <SelectValue placeholder={placeholder} />
      </SelectTrigger>
      <SelectContent alignItemWithTrigger={false} className="min-w-48">
        {groups.map((g) => (
          <SelectGroup key={g}>
            {g && <SelectLabel>{g}</SelectLabel>}
            {options
              .filter((o) => (o.group ?? "") === g)
              .map((o) => (
                <SelectItem key={o.value} value={o.value}>
                  {o.label}
                </SelectItem>
              ))}
          </SelectGroup>
        ))}
      </SelectContent>
    </Select>
  )
}
