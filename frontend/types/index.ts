// types/index.ts — Mirrors the backend run_pipeline() return dict

export interface DatasetAnalysis {
  num_rows: number
  num_cols: number
  num_features_used: number
  missing_values: number
  missing_ratio: number
  num_numeric: number
  num_categorical: number
  numeric_ratio: number
  size: "small" | "medium" | "large"
  target_column: string
  num_classes: number
  notes: string[]
}

export interface ClassificationMetrics {
  mean: number
  std: number
  all_scores: number[]
}

export interface ClusteringResults {
  kmeans: { silhouette_score: number }
  hierarchical: { silhouette_score: number }
  best: string
  n_clusters: number
  rows_used: number
}

export interface PipelineResult {
  task: "classification"
  analysis: DatasetAnalysis
  supervised_results: Record<string, ClassificationMetrics>
  best_model: string
  baseline: { mean: number; beaten: boolean }
  clustering_results: ClusteringResults
  agent_report: string
  report_source: "groq" | "local"
}
