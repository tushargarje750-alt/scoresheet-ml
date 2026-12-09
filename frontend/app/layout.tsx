import type { Metadata } from "next"
import "./globals.css"

export const metadata: Metadata = {
  title: "ScoreSheet ML",
  description: "Compare classifier rankings and clustering results on your CSV dataset.",
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>
}
