export type AnswerMode =
  | 'generative'
  | 'extractive'

export type AnswerStatus =
  | 'verified'
  | 'partially_verified'
  | 'insufficient_evidence'
  | 'conflicting_evidence'

export type ClaimStatus =
  | 'supported'
  | 'unsupported'
  | 'contradicted'
  | 'conflicting'

export interface QARequest {
  query: string
  document_id: number | null
  answer_mode: AnswerMode
  enable_conflict_analysis: boolean
  top_k?: number
  candidate_k?: number
  rerank_k?: number
  context_aware?: boolean
}

export interface NLIPrediction {
  entailment: number
  contradiction: number
  neutral: number
}

export interface EvidenceVerification {
  evidence_id: string
  prediction: NLIPrediction
}

export interface ClaimVerification {
  claim: string
  status: ClaimStatus
  evidence_results: EvidenceVerification[]
}

export interface VerifiedAnswer {
  status: AnswerStatus
  source_conflict: boolean
  supported_claims: ClaimVerification[]
  rejected_claims: ClaimVerification[]
  conflicting_claims: ClaimVerification[]
  total_claims: number
}

export interface QAEvidence {
  evidence_id: string
  document_id: number
  document_name: string
  page_number: number
  chunk_index: number
  text: string
  reranker_score: number
}

export interface SourceMatchedExcerpt {
  status: 'source_matched_unverified'
  evidence_id: string
  text: string
  start_char: number
  end_char: number
}

export interface SourceClaim {
  claim_id: string
  evidence_id: string
  document_id: number
  text: string
  start_char: number
  end_char: number
}

export interface ConflictFinding {
  pair: {
    left: SourceClaim
    right: SourceClaim
  }

  decision:
    | 'conflict'
    | 'uncertain'
    | 'no_conflict_detected'

  reason: string
  potential_conflict: boolean
}

export interface ConflictAnalysis {
  status:
    | 'not_run'
    | 'not_applicable'
    | 'completed'
    | 'partial'
    | 'failed'

  claims: SourceClaim[]
  findings: ConflictFinding[]

  verified_conflict_count: number
  potential_conflict_count: number
  uncertain_count: number
  no_conflict_detected_count: number

  elapsed_ms: number
}

export interface RetrievalStatistics {
  retrieved_candidates: number
  selected_evidence: number
  omitted_chunks: number
  total_characters: number
}

export interface PipelineTimings {
  retrieval_ms: number
  context_ms: number
  generation_ms: number
  verification_ms: number
  filtering_ms: number
  conflict_analysis_ms: number
  total_ms: number
}

export interface VerifiedQAResponse {
  question: string
  answer_mode: AnswerMode
  answer: VerifiedAnswer
  evidence: QAEvidence[]
  retrieval: RetrievalStatistics
  timings: PipelineTimings
  conflict_analysis: ConflictAnalysis
  source_matched_excerpts: SourceMatchedExcerpt[]
  supported_count: number
  rejected_count: number
  conflicting_count: number
  support_ratio: number
}