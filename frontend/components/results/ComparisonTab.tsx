"use client"

import { motion } from "framer-motion"
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Cell, ReferenceLine,
} from "recharts"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import type { PipelineResult } from "@/types"
import { adjusted, fmt } from "@/lib/utils"

const PALETTE = ["#4cc9ae", "#06b6d4", "#10b981", "#f59e0b", "#ef4444", "#ec4899"]

interface TooltipProps {
  active?: boolean
  label?: string
  payload?: { name: string; value: number; fill: string }[]
}

const CustomTooltip = ({ active, payload, label }: TooltipProps) => {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-lg border border-slate-700 bg-slate-800 p-3 text-xs shadow-xl">
      <p className="mb-1 font-semibold text-white">{label}</p>
      {payload.map((p) => (
        <p key={p.name} style={{ color: p.fill }}>
          {p.name}: {fmt(p.value)}
        </p>
      ))}
    </div>
  )
}

export function ComparisonTab({ result }: { result: PipelineResult }) {
  const { supervised_results, baseline, best_model, clustering_results } = result

  const rows = Object.entries(supervised_results)
    .map(([name, m], i) => ({
      name, f1: m.mean, std: m.std, adjusted: adjusted(m), color: PALETTE[i % PALETTE.length],
    }))
    .sort((a, b) => b.adjusted - a.adjusted)

  const clusterRows = [
    { name: "K-Means",      score: clustering_results.kmeans.silhouette_score },
    { name: "Hierarchical", score: clustering_results.hierarchical.silhouette_score },
  ].sort((a, b) => b.score - a.score)

  return (
    <div className="space-y-6">

      {/* ── Comparison Table ─────────────────────────────────────────── */}
      <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}>
        <Card className="border-slate-700 bg-slate-800/60">
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-semibold text-slate-300">
              Classification — Model Comparison Table
            </CardTitle>
            <p className="text-xs text-slate-500">5-Fold Cross-Validation · F1-Macro · Ranked by mean minus half the std dev</p>
          </CardHeader>
          <CardContent>
            <div className="overflow-x-auto"><table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-700 text-left text-xs uppercase tracking-wider text-slate-500">
                  <th className="pb-2 pr-4">Model</th>
                  <th className="pb-2 pr-4">Mean F1</th>
                  <th className="pb-2 pr-4">Std Dev</th>
                  <th className="pb-2">Adjusted</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((m, i) => (
                  <motion.tr
                    key={m.name}
                    initial={{ opacity: 0, x: -10 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: i * 0.06 }}
                    className={`border-b border-slate-700/50 ${m.name === best_model ? "bg-teal-500/10" : ""}`}
                  >
                    <td className="py-2.5 pr-4 font-medium text-white">
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{ background: m.color }}
                        />
                        {m.name}
                        {m.name === best_model && (
                          <Badge className="border-teal-500/30 bg-teal-500/20 text-xs text-teal-300">
                            Best
                          </Badge>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5 pr-4 text-emerald-400">{fmt(m.f1)}</td>
                    <td className="py-2.5 pr-4 text-slate-400">{fmt(m.std)}</td>
                    <td className="py-2.5 text-cyan-400">{fmt(m.adjusted)}</td>
                  </motion.tr>
                ))}
                <tr className="text-slate-400">
                  <td className="py-2.5 pr-4">Random guessing</td>
                  <td className="py-2.5 pr-4">{fmt(baseline.mean)}</td>
                  <td className="py-2.5 pr-4">–</td>
                  <td className="py-2.5">–</td>
                </tr>
              </tbody>
            </table></div>
          </CardContent>
        </Card>
      </motion.div>

      {/* ── F1 Bar Chart ─────────────────────────────────────────────── */}
      <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.05 }}>
        <Card className="border-slate-700 bg-slate-800/60">
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-semibold text-slate-300">F1-Macro Score per Model</CardTitle>
            <p className="text-xs text-slate-500">Higher is better · Best model in teal · Dashed line is random guessing</p>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={rows} barCategoryGap="30%">
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} tickFormatter={(v) => v.toFixed(2)} />
                <Tooltip content={<CustomTooltip />} />
                <Bar dataKey="f1" name="F1 Score" radius={[4, 4, 0, 0]}>
                  {rows.map((d, i) => (
                    <Cell key={i} fill={d.name === best_model ? "#4cc9ae" : "#334155"} />
                  ))}
                </Bar>
                <ReferenceLine y={baseline.mean} stroke="#f59e0b" strokeDasharray="6 4" />
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </motion.div>

      {/* ── Clustering Bar Chart ─────────────────────────────────────── */}
      <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }}>
        <Card className="border-slate-700 bg-slate-800/60">
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-semibold text-slate-300">
              Clustering — Silhouette Score
            </CardTitle>
            <p className="text-xs text-slate-500">
              Measures cluster separation · &gt;0.5 good · 0.25–0.5 moderate · &lt;0.25 poor
            </p>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={160}>
              <BarChart data={clusterRows} barCategoryGap="40%">
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 12 }} />
                <YAxis domain={[-1, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} tickFormatter={(v) => v.toFixed(2)} />
                <Tooltip content={<CustomTooltip />} />
                <Bar dataKey="score" name="Silhouette" radius={[4, 4, 0, 0]}>
                  {clusterRows.map((d, i) => (
                    <Cell key={i} fill={d.name === clustering_results.best ? "#10b981" : "#334155"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </motion.div>

    </div>
  )
}
