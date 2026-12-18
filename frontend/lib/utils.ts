import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function fmt(n: number, decimals = 4) {
  return n.toFixed(decimals)
}

// Mean F1 minus half its standard deviation: the score models are ranked by
export function adjusted(m: { mean: number; std: number }) {
  return m.mean - 0.5 * m.std
}

export function pct(n: number) {
  return `${(n * 100).toFixed(1)}%`
}
